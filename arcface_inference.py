#!/usr/bin/env python3
"""
ArcFace Inference Wrapper

Communication with arcface_wrapper C daemon using separate reader thread
to prevent pipe deadlock. Returns embedding vectors for biometric matching.

Architecture:
    Main Thread:    write(stdin) → wait on queue
    Reader Thread:  read(stdout) → put to queue

Protocol:
    Request:  MAGIC(4B) + SIZE(4B) + DATA(37632B)
    Response: MAGIC(4B) + SIZE(4B) + DATA(2048B)  # float32[512] after dequant+L2norm

Model: Full INT8 (arcface_full_int8.tflite)
    Input:  int8[1,112,112,3]  - quantized with scale=0.0078125, zp=-1
    Output: int8[1,512]        - quantized with scale=0.03912787, zp=5
    
Note: The C wrapper performs dequantization and L2 normalization,
      so this Python code receives ready-to-use float32 embeddings.
"""

import os
import subprocess
import struct
import time
import queue
import resource
import select
import fcntl
import numpy as np
import threading
from typing import Optional

# Protocol constants
MAGIC_ARFC = 0x43465241   # "ARFC" - inference request
MAGIC_QUIT = 0x54495551   # "QUIT" - shutdown
MAGIC_PING = 0x474E4950   # "PING" - health check
MAGIC_OUTP = 0x5054554F   # "OUTP" - output response
MAGIC_PONG = 0x474E4F50   # "PONG" - ping response
MAGIC_FAIL = 0x4C494146   # "FAIL" - error response

INPUT_SIZE = 37632     # 1 * 112 * 112 * 3 (NHWC int8)
OUTPUT_SIZE = 2048     # 512-dim embedding (float32 = 512 * 4 bytes, after dequant in C wrapper)


class ArcFaceInference:
    """
    ArcFace inference using C wrapper daemon with threaded reader.
    
    Uses separate thread to continuously read stdout, preventing
    pipe buffer deadlock when request/response exceed 64KB.
    
    Usage:
        arcface = ArcFaceInference(wrapper_path, model_path, config)
        arcface.start()
        
        # For each aligned face:
        embedding = arcface.infer(aligned_face_112x112)
        if embedding is not None:
            # embedding is float32[512], L2 normalized
            similarity = np.dot(embedding, anchor_embedding)
        
        arcface.stop()
    """
    
    def __init__(self, wrapper_path: str, model_path: str, config: dict):
        """
        Initialize ArcFace inference.
        
        Args:
            wrapper_path: Path to arcface_wrapper binary
            model_path: Path to ArcFace .tflite model
            config: Dict with arcface configuration
        """
        self.wrapper_path = wrapper_path
        self.model_path = model_path
        self.config = config
        
        self.process = None
        self.running = False
        self.shutting_down = False
        self._wrapper_ready = False
        
        # Threading
        self.reader_thread = None
        self.stderr_thread = None
        self.response_queue = queue.Queue()
        self.write_lock = threading.Lock()
        
        # ArcFace config
        self.input_size = config.get('input_size', 112)
        self.embedding_dim = config.get('embedding_dim', 512)
        
        # Quantization parameters for Full INT8 model
        # Input:  real = 0.0078125 * (q + 1)  =>  scale=0.0078125, zero_point=-1
        # Output: Handled by C wrapper (dequantization + L2 norm)
        self.input_scale = config.get('input_scale', 0.0078125)
        self.input_zero_point = config.get('input_zero_point', -1)
        
        # Output quantization (for reference - handled by C wrapper)
        # real = 0.03912786766886711 * (q - 5)
        self.output_scale = config.get('output_scale', 0.03912786766886711)
        self.output_zero_point = config.get('output_zero_point', 5)
        
        # Statistics
        self.inference_count = 0
        self.total_time_ms = 0
        self.errors = 0
        
        # Diagnostics
        self.last_error_reason = None
        self.consecutive_errors = 0
        self.last_successful_inference = None
    
    def _set_nonblocking(self, fd):
        """Set file descriptor to non-blocking mode."""
        flags = fcntl.fcntl(fd, fcntl.F_GETFL)
        fcntl.fcntl(fd, fcntl.F_SETFL, flags | os.O_NONBLOCK)
    
    def _set_blocking(self, fd):
        """Set file descriptor to blocking mode."""
        flags = fcntl.fcntl(fd, fcntl.F_GETFL)
        fcntl.fcntl(fd, fcntl.F_SETFL, flags & ~os.O_NONBLOCK)
    
    def _write_with_timeout(self, data: bytes, timeout: float) -> bool:
        """
        Write data to stdin with timeout protection using non-blocking I/O.
        
        Returns:
            True if all data written, False on timeout/error
        """
        if self.process is None or self.process.stdin is None:
            return False
        
        stdin_fd = self.process.stdin.fileno()
        total_written = 0
        start_time = time.time()
        
        self._set_nonblocking(stdin_fd)
        
        try:
            while total_written < len(data):
                elapsed = time.time() - start_time
                if elapsed > timeout:
                    print(f"[ARCFACE-DIAG] Write timeout! Written {total_written}/{len(data)} bytes in {elapsed:.1f}s")
                    return False
                
                remaining_timeout = timeout - elapsed
                
                try:
                    _, writable, _ = select.select([], [self.process.stdin], [], min(0.5, remaining_timeout))
                except (ValueError, OSError) as e:
                    print(f"[ARCFACE-DIAG] select() error: {e}")
                    return False
                
                if not writable:
                    if self.process.poll() is not None:
                        print(f"[ARCFACE-DIAG] Process died during write, rc={self.process.returncode}")
                        return False
                    continue
                
                try:
                    chunk = data[total_written:total_written + 65536]
                    written = os.write(stdin_fd, chunk)
                    total_written += written
                except BlockingIOError:
                    continue
                except (BrokenPipeError, OSError) as e:
                    print(f"[ARCFACE-DIAG] Write error: {e}")
                    return False
            
            return True
            
        finally:
            try:
                self._set_blocking(stdin_fd)
            except:
                pass
    
    def _reader_loop(self):
        """
        Reader thread - continuously reads stdout and puts responses to queue.
        """
        print("[ARCFACE-READER] Thread started")
        
        if self.process is None or self.process.stdout is None:
            print("[ARCFACE-READER] No process/stdout, exiting")
            return
        
        stdout_fd = self.process.stdout.fileno()
        
        while self.running and not self.shutting_down:
            try:
                if self.process is None or self.process.poll() is not None:
                    if not self.shutting_down:
                        print("[ARCFACE-READER] Process died, exiting")
                    break
                
                # Read header (8 bytes)
                header = self._read_exact(stdout_fd, 8, timeout=None)
                
                if header is None:
                    continue
                
                if len(header) == 0:
                    if not self.shutting_down:
                        print("[ARCFACE-READER] EOF on stdout")
                    break
                
                if len(header) != 8:
                    if not self.shutting_down:
                        print(f"[ARCFACE-READER] Incomplete header: {len(header)}/8 bytes")
                        self.response_queue.put(('ERROR', f'header_incomplete_{len(header)}', None))
                    continue
                
                magic, size = struct.unpack('<II', header)
                
                # Read payload
                if size > 0:
                    payload = self._read_exact(stdout_fd, size, timeout=10.0)
                    
                    if payload is None or len(payload) != size:
                        if not self.shutting_down:
                            got = len(payload) if payload else 0
                            print(f"[ARCFACE-READER] Incomplete payload: {got}/{size}")
                            self.response_queue.put(('ERROR', f'payload_incomplete_{got}', None))
                        continue
                else:
                    payload = b''
                
                self.response_queue.put((magic, size, payload))
                
            except Exception as e:
                if not self.shutting_down:
                    print(f"[ARCFACE-READER] Exception: {e}")
                    self.response_queue.put(('ERROR', str(e), None))
                break
        
        print("[ARCFACE-READER] Thread stopped")
    
    def _read_exact(self, fd, n, timeout=None):
        """
        Read exactly n bytes from file descriptor.
        """
        data = b''
        deadline = time.time() + timeout if timeout else None
        
        while len(data) < n:
            if self.shutting_down:
                return None
            
            if deadline:
                remaining_time = deadline - time.time()
                if remaining_time <= 0:
                    return None
                select_timeout = min(1.0, remaining_time)
            else:
                select_timeout = 1.0
            
            try:
                readable, _, _ = select.select([fd], [], [], select_timeout)
            except (ValueError, OSError) as e:
                if not self.shutting_down:
                    print(f"[ARCFACE-READER] select() error: {e}")
                return None
            
            if not readable:
                if self.process is None or self.process.poll() is not None:
                    if not self.shutting_down:
                        print(f"[ARCFACE-READER] Process died during read")
                    return None
                continue
            
            try:
                chunk = os.read(fd, n - len(data))
                if not chunk:
                    return data if data else b''
                data += chunk
            except BlockingIOError:
                continue
            except (OSError, IOError) as e:
                if not self.shutting_down:
                    print(f"[ARCFACE-READER] os.read() error: {e}")
                return None
        
        return data
    
    def _stderr_reader_loop(self):
        """Read stderr and print wrapper logs. Also signals when wrapper is ready."""
        while self.process and self.process.poll() is None:
            try:
                line = self.process.stderr.readline()
                if not line:
                    break
                decoded = line.decode().strip()
                if decoded:
                    print(f"[ARCFACE-C] {decoded}")
                    if "Ready" in decoded and "waiting for requests" in decoded:
                        self._wrapper_ready = True
            except:
                if self.shutting_down:
                    break
                continue
    
    def start(self) -> bool:
        """Start the wrapper daemon process and reader thread."""
        if self.running:
            return True
        
        if not os.path.exists(self.wrapper_path):
            print(f"[ARCFACE] ERROR: Wrapper not found: {self.wrapper_path}")
            return False
        
        if not os.path.exists(self.model_path):
            print(f"[ARCFACE] ERROR: Model not found: {self.model_path}")
            return False
        
        try:
            # Check if CPU mode is requested
            use_cpu = self.config.get('use_cpu', False)
            
            print(f"[ARCFACE] Starting wrapper: {self.wrapper_path}")
            print(f"[ARCFACE] Model: {self.model_path}")
            if use_cpu:
                print(f"[ARCFACE] Backend: CPU (--cpu flag)")
            else:
                print(f"[ARCFACE] Initializing NPU (this takes ~3-5 seconds)...")
            
            self._wrapper_ready = False
            
            # Build command with optional --cpu flag
            cmd = [self.wrapper_path, self.model_path]
            if use_cpu:
                cmd.append('--cpu')
            
            self.process = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0
            )
            
            # Start stderr reader thread
            self.stderr_thread = threading.Thread(
                target=self._stderr_reader_loop,
                daemon=True,
                name="ArcFace-stderr"
            )
            self.stderr_thread.start()
            
            # Wait for wrapper to be ready
            timeout_sec = 15
            start_time = time.time()
            
            while time.time() - start_time < timeout_sec:
                if self.process.poll() is not None:
                    print(f"[ARCFACE] ERROR: Wrapper died with code {self.process.returncode}")
                    self.process = None
                    return False
                
                if self._wrapper_ready:
                    break
                
                time.sleep(0.1)
            
            if not self._wrapper_ready:
                print(f"[ARCFACE] ERROR: Timeout waiting for wrapper ready signal")
                self.process.kill()
                self.process = None
                return False
            
            # Clear queue
            while not self.response_queue.empty():
                try:
                    self.response_queue.get_nowait()
                except queue.Empty:
                    break
            
            self.running = True
            self.shutting_down = False
            self.consecutive_errors = 0
            self.last_successful_inference = time.time()
            
            # Start reader thread AFTER wrapper is ready
            self.reader_thread = threading.Thread(
                target=self._reader_loop,
                daemon=True,
                name="ArcFace-reader"
            )
            self.reader_thread.start()
            
            print(f"[ARCFACE] Wrapper ready (NPU initialized, reader thread started)")
            return True
            
        except Exception as e:
            print(f"[ARCFACE] ERROR starting wrapper: {e}")
            if self.process:
                try:
                    self.process.kill()
                except:
                    pass
            self.process = None
            return False
    
    def stop(self):
        """Stop the wrapper daemon gracefully."""
        if not self.running and self.process is None:
            return
        
        print("[ARCFACE] Stopping wrapper...")
        self.shutting_down = True
        self.running = False
        
        if self.process:
            try:
                if self.process.poll() is None:
                    try:
                        quit_cmd = struct.pack('<II', MAGIC_QUIT, 0)
                        self.process.stdin.write(quit_cmd)
                        self.process.stdin.flush()
                    except:
                        pass
                    
                    try:
                        self.process.stdin.close()
                    except:
                        pass
                    
                    try:
                        self.process.wait(timeout=3.0)
                        print("[ARCFACE] Wrapper exited gracefully")
                    except subprocess.TimeoutExpired:
                        print("[ARCFACE] Graceful shutdown failed, terminating...")
                        self.process.terminate()
                        try:
                            self.process.wait(timeout=2.0)
                        except:
                            self.process.kill()
                            self.process.wait(timeout=1.0)
            except Exception as e:
                print(f"[ARCFACE] Error stopping wrapper: {e}")
                try:
                    self.process.kill()
                except:
                    pass
            self.process = None
        
        # Wait for threads
        if self.reader_thread and self.reader_thread.is_alive():
            self.reader_thread.join(timeout=2.0)
        self.reader_thread = None
        
        if self.stderr_thread and self.stderr_thread.is_alive():
            self.stderr_thread.join(timeout=1.0)
        self.stderr_thread = None
        
        # Clear queue
        while not self.response_queue.empty():
            try:
                self.response_queue.get_nowait()
            except queue.Empty:
                break
        
        print(f"[ARCFACE] Stopped (total inferences: {self.inference_count})")
    
    def infer(self, aligned_face_rgb: np.ndarray) -> Optional[np.ndarray]:
        """
        Run ArcFace inference on aligned 112x112 face.
        
        Args:
            aligned_face_rgb: RGB image [112, 112, 3] uint8
            
        Returns:
            L2-normalized embedding float32[512], or None on error
        """
        if not self.running or self.shutting_down:
            return None
        
        try:
            t0 = time.time()
            
            # Validate input
            if aligned_face_rgb.shape != (112, 112, 3):
                print(f"[ARCFACE] Invalid input shape: {aligned_face_rgb.shape}, expected (112, 112, 3)")
                self.errors += 1
                self.consecutive_errors += 1
                return None
            
            # Quantize input for ArcFace Full INT8 model
            # Model expects normalization to [-1, 1] range: (pixel - 127.5) / 128.0
            # Then quantization: q = round(normalized / scale) + zero_point
            # With scale=0.0078125 and zero_point=-1:
            #   q = round(((pixel - 127.5) / 128.0) / 0.0078125) - 1
            #   q = round((pixel - 127.5) / 1.0) - 1  (since 128 * 0.0078125 = 1.0)
            #   q = pixel - 128.5 (rounded and clipped)
            img_float = aligned_face_rgb.astype(np.float32)
            img_normalized = (img_float - 127.5) / 128.0  # Normalize to [-1, 1]
            img_quantized = np.round(img_normalized / self.input_scale).astype(np.int32) + self.input_zero_point
            img_quantized = np.clip(img_quantized, -128, 127).astype(np.int8)
            
            input_data = img_quantized.tobytes()
            
            if len(input_data) != INPUT_SIZE:
                print(f"[ARCFACE] Invalid input size: {len(input_data)}, expected {INPUT_SIZE}")
                self.errors += 1
                self.consecutive_errors += 1
                return None
            
            if self.shutting_down:
                return None
            
            # Prepare request
            header = struct.pack('<II', MAGIC_ARFC, INPUT_SIZE)
            request_data = header + input_data
            
            # Clear stale responses
            stale_count = 0
            while not self.response_queue.empty():
                try:
                    self.response_queue.get_nowait()
                    stale_count += 1
                except queue.Empty:
                    break
            if stale_count > 0:
                print(f"[ARCFACE-DIAG] Cleared {stale_count} stale responses")
            
            # Send request
            with self.write_lock:
                if self.shutting_down or self.process is None:
                    return None
                
                if self.process.poll() is not None:
                    print(f"[ARCFACE-DIAG] Process dead before write, rc={self.process.returncode}")
                    self.last_error_reason = "process_dead_before_write"
                    self.errors += 1
                    self.consecutive_errors += 1
                    return None
                
                if not self._write_with_timeout(request_data, timeout=3.0):
                    self.last_error_reason = "write_timeout"
                    self.errors += 1
                    self.consecutive_errors += 1
                    return None
            
            # Wait for response
            try:
                response = self.response_queue.get(timeout=5.0)
            except queue.Empty:
                if not self.shutting_down:
                    print(f"[ARCFACE-DIAG] Response timeout (5s), infer_count={self.inference_count}")
                    self.last_error_reason = "response_timeout"
                    self.errors += 1
                    self.consecutive_errors += 1
                return None
            
            if self.shutting_down:
                return None
            
            # Parse response
            magic, size, payload = response
            
            if magic == 'ERROR':
                if not self.shutting_down:
                    print(f"[ARCFACE-DIAG] Reader error: {size}")
                    self.last_error_reason = f"reader_error:{size}"
                    self.errors += 1
                    self.consecutive_errors += 1
                return None
            
            if magic == MAGIC_FAIL:
                error_msg = payload.decode() if payload else "unknown"
                if not self.shutting_down:
                    print(f"[ARCFACE-DIAG] Wrapper returned FAIL: {error_msg}")
                    self.last_error_reason = f"wrapper_fail:{error_msg}"
                    self.errors += 1
                    self.consecutive_errors += 1
                return None
            
            if magic != MAGIC_OUTP or size != OUTPUT_SIZE:
                if not self.shutting_down:
                    print(f"[ARCFACE-DIAG] Invalid response: magic=0x{magic:08X}, size={size}")
                    self.last_error_reason = f"invalid_magic_0x{magic:08X}"
                    self.errors += 1
                    self.consecutive_errors += 1
                return None
            
            # Parse embedding (float32 - C wrapper already did dequantization + L2 norm)
            embedding_float = np.frombuffer(payload, dtype=np.float32).copy()
            
            # Note: L2 normalization is already done by C wrapper
            # No additional processing needed here
            
            elapsed_ms = (time.time() - t0) * 1000
            self.inference_count += 1
            self.total_time_ms += elapsed_ms
            self.consecutive_errors = 0
            self.last_successful_inference = time.time()
            
            # Diagnostic logging
            if self.inference_count % 100 == 0:
                mem_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
                avg_ms = self.total_time_ms / self.inference_count
                print(f"[ARCFACE-DIAG] Milestone #{self.inference_count}: "
                      f"mem={mem_mb:.0f}MB, avg={avg_ms:.1f}ms, errors={self.errors}")
            
            if elapsed_ms > 200:
                print(f"[ARCFACE-DIAG] Slow inference: {elapsed_ms:.0f}ms (count={self.inference_count})")
            
            return embedding_float
            
        except Exception as e:
            self.errors += 1
            self.consecutive_errors += 1
            if not self.shutting_down:
                print(f"[ARCFACE-DIAG] Exception: {type(e).__name__}: {e}")
                self.last_error_reason = f"exception:{type(e).__name__}"
                import traceback
                traceback.print_exc()
            return None
    
    def get_stats(self) -> dict:
        """Get inference statistics."""
        avg_ms = self.total_time_ms / self.inference_count if self.inference_count > 0 else 0
        return {
            'inference_count': self.inference_count,
            'errors': self.errors,
            'consecutive_errors': self.consecutive_errors,
            'avg_inference_ms': avg_ms,
            'running': self.running,
            'last_error_reason': self.last_error_reason,
            'last_successful_inference': self.last_successful_inference
        }
