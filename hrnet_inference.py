#!/usr/bin/env python3
"""
HRNet Inference Wrapper

Communication with hrnet_wrapper C daemon using separate reader thread
to prevent pipe deadlock. Returns raw heatmaps for LandmarkStabilizer.

Architecture:
    Main Thread:    write(stdin) → wait on queue
    Reader Thread:  read(stdout) → put to queue

Protocol:
    Request:  MAGIC(4B) + SIZE(4B) + DATA(196608B)
    Response: MAGIC(4B) + SIZE(4B) + DATA(118784B)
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
import cv2
import threading
from typing import Optional

# Protocol constants
MAGIC_HRNT = 0x544E5248   # "HRNT" - inference request
MAGIC_QUIT = 0x54495551   # "QUIT" - shutdown
MAGIC_PING = 0x474E4950   # "PING" - health check
MAGIC_OUTP = 0x5054554F   # "OUTP" - output response
MAGIC_PONG = 0x474E4F50   # "PONG" - ping response
MAGIC_FAIL = 0x4C494146   # "FAIL" - error response

INPUT_SIZE = 196608    # 1 * 3 * 256 * 256
OUTPUT_SIZE = 118784   # 1 * 29 * 64 * 64


class HRNetInference:
    """
    HRNet inference using C wrapper daemon with threaded reader.
    
    Uses separate thread to continuously read stdout, preventing
    pipe buffer deadlock when request/response exceed 64KB.
    
    Usage:
        hrnet = HRNetInference(wrapper_path, model_path, config)
        hrnet.start()
        
        # For each face crop:
        heatmaps = hrnet.infer(face_crop_rgb)
        if heatmaps is not None:
            result = stabilizer.process(heatmaps, crop_info)
        
        hrnet.stop()
    """
    
    def __init__(self, wrapper_path: str, model_path: str, config: dict):
        """
        Initialize HRNet inference.
        
        Args:
            wrapper_path: Path to hrnet_wrapper binary
            model_path: Path to HRNet .tflite model
            config: Dict with hrnet configuration
        """
        self.wrapper_path = wrapper_path
        self.model_path = model_path
        self.config = config
        
        self.process = None
        self.running = False
        self.shutting_down = False
        self._wrapper_ready = False  # Signaled by stderr reader when wrapper is ready
        
        # Threading
        self.reader_thread = None
        self.stderr_thread = None
        self.response_queue = queue.Queue()
        self.write_lock = threading.Lock()  # Serialize writes to stdin
        
        # HRNet config
        self.input_size = config.get('input_size', 256)
        self.heatmap_size = config.get('heatmap_size', 64)
        self.num_landmarks = config.get('num_landmarks', 29)
        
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
        
        # Set non-blocking
        self._set_nonblocking(stdin_fd)
        
        try:
            while total_written < len(data):
                elapsed = time.time() - start_time
                if elapsed > timeout:
                    print(f"[HRNET-DIAG] Write timeout! Written {total_written}/{len(data)} bytes in {elapsed:.1f}s")
                    return False
                
                remaining_timeout = timeout - elapsed
                
                # Wait for stdin to be writable
                try:
                    _, writable, _ = select.select([], [self.process.stdin], [], min(0.5, remaining_timeout))
                except (ValueError, OSError) as e:
                    print(f"[HRNET-DIAG] select() error: {e}")
                    return False
                
                if not writable:
                    # Check if process died
                    if self.process.poll() is not None:
                        print(f"[HRNET-DIAG] Process died during write, rc={self.process.returncode}")
                        return False
                    continue
                
                # Write chunk
                try:
                    chunk = data[total_written:total_written + 65536]
                    written = os.write(stdin_fd, chunk)
                    total_written += written
                except BlockingIOError:
                    continue
                except (BrokenPipeError, OSError) as e:
                    print(f"[HRNET-DIAG] Write error: {e}")
                    return False
            
            return True
            
        finally:
            # Restore blocking mode
            try:
                self._set_blocking(stdin_fd)
            except:
                pass
    
    def _reader_loop(self):
        """
        Reader thread - continuously reads stdout and puts responses to queue.
        
        Uses os.read() directly for more reliable pipe reading.
        Waits indefinitely for data - timeout is handled in infer() via queue.get().
        """
        print("[HRNET-READER] Thread started")
        
        if self.process is None or self.process.stdout is None:
            print("[HRNET-READER] No process/stdout, exiting")
            return
        
        stdout_fd = self.process.stdout.fileno()
        
        while self.running and not self.shutting_down:
            try:
                if self.process is None or self.process.poll() is not None:
                    if not self.shutting_down:
                        print("[HRNET-READER] Process died, exiting")
                    break
                
                # Read header (8 bytes) - wait forever
                # Real timeout is in infer() via queue.get(timeout=5.0)
                header = self._read_exact(stdout_fd, 8, timeout=None)
                
                if header is None:
                    # Shutting down or process died - just continue/exit
                    continue
                
                if len(header) == 0:
                    # EOF
                    if not self.shutting_down:
                        print("[HRNET-READER] EOF on stdout")
                    break
                
                if len(header) != 8:
                    if not self.shutting_down:
                        print(f"[HRNET-READER] Incomplete header: {len(header)}/8 bytes")
                        self.response_queue.put(('ERROR', f'header_incomplete_{len(header)}', None))
                    continue
                
                magic, size = struct.unpack('<II', header)
                
                # Read payload - short timeout since header already arrived
                if size > 0:
                    payload = self._read_exact(stdout_fd, size, timeout=10.0)
                    
                    if payload is None or len(payload) != size:
                        if not self.shutting_down:
                            got = len(payload) if payload else 0
                            print(f"[HRNET-READER] Incomplete payload: {got}/{size}")
                            self.response_queue.put(('ERROR', f'payload_incomplete_{got}', None))
                        continue
                else:
                    payload = b''
                
                # Put complete response to queue
                self.response_queue.put((magic, size, payload))
                
            except Exception as e:
                if not self.shutting_down:
                    print(f"[HRNET-READER] Exception: {e}")
                    self.response_queue.put(('ERROR', str(e), None))
                break
        
        print("[HRNET-READER] Thread stopped")
    
    def _read_exact(self, fd, n, timeout=None):
        """
        Read exactly n bytes from file descriptor.
        Uses select() + os.read() for reliable pipe reading.
        
        Args:
            fd: File descriptor
            n: Number of bytes to read
            timeout: Timeout in seconds, None = wait forever
        
        Returns:
            bytes if successful, None on error, empty bytes on EOF
        """
        data = b''
        deadline = time.time() + timeout if timeout else None
        
        while len(data) < n:
            if self.shutting_down:
                return None
            
            # Calculate remaining time (None = infinite)
            if deadline:
                remaining_time = deadline - time.time()
                if remaining_time <= 0:
                    return None
                select_timeout = min(1.0, remaining_time)
            else:
                select_timeout = 1.0  # Check shutdown flag every 1s
            
            # Wait for data with select
            try:
                readable, _, _ = select.select([fd], [], [], select_timeout)
            except (ValueError, OSError) as e:
                if not self.shutting_down:
                    print(f"[HRNET-READER] select() error: {e}")
                return None
            
            if not readable:
                # Check if process died
                if self.process and self.process.poll() is not None:
                    if not self.shutting_down:
                        print(f"[HRNET-READER] Process died during read")
                    return None
                continue
            
            # Read available data
            try:
                chunk = os.read(fd, n - len(data))
                if not chunk:
                    # EOF
                    return data if data else b''
                data += chunk
            except BlockingIOError:
                continue
            except (OSError, IOError) as e:
                if not self.shutting_down:
                    print(f"[HRNET-READER] os.read() error: {e}")
                return None
        
        return data
    
    def _stderr_reader_loop(self):
        """Read stderr and print wrapper logs. Also signals when wrapper is ready."""
        # Note: Don't check self.running here - we want to read stderr
        # even during initialization before self.running is set True
        while self.process and self.process.poll() is None:
            try:
                line = self.process.stderr.readline()
                if not line:
                    break
                decoded = line.decode().strip()
                if decoded:
                    print(f"[HRNET-C] {decoded}")
                    # Signal ready when we see the "Ready" message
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
            print(f"[HRNET] ERROR: Wrapper not found: {self.wrapper_path}")
            return False
        
        if not os.path.exists(self.model_path):
            print(f"[HRNET] ERROR: Model not found: {self.model_path}")
            return False
        
        try:
            print(f"[HRNET] Starting wrapper: {self.wrapper_path}")
            print(f"[HRNET] Initializing NPU (this takes ~3-5 seconds)...")
            
            # Flag to signal when wrapper is ready
            self._wrapper_ready = False
            
            self.process = subprocess.Popen(
                [self.wrapper_path, self.model_path],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0
            )
            
            # Start stderr reader thread (also watches for "Ready" signal)
            self.stderr_thread = threading.Thread(
                target=self._stderr_reader_loop, 
                daemon=True,
                name="HRNet-stderr"
            )
            self.stderr_thread.start()
            
            # Wait for wrapper to be ready (signaled by stderr reader seeing "Ready")
            timeout_sec = 15
            start_time = time.time()
            
            while time.time() - start_time < timeout_sec:
                # Check if process died
                if self.process.poll() is not None:
                    print(f"[HRNET] ERROR: Wrapper died with code {self.process.returncode}")
                    self.process = None
                    return False
                
                # Check if wrapper signaled ready
                if self._wrapper_ready:
                    break
                
                time.sleep(0.1)
            
            if not self._wrapper_ready:
                print(f"[HRNET] ERROR: Timeout waiting for wrapper ready signal")
                self.process.kill()
                self.process = None
                return False
            
            # Clear queue before starting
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
                name="HRNet-reader"
            )
            self.reader_thread.start()
            
            print(f"[HRNET] Wrapper ready (NPU initialized, reader thread started)")
            return True
            
        except Exception as e:
            print(f"[HRNET] ERROR: Failed to start wrapper: {e}")
            import traceback
            traceback.print_exc()
            if self.process:
                self.process.kill()
            self.process = None
            return False
    
    def stop(self):
        """Stop the wrapper daemon process and reader thread."""
        print(f"[HRNET-DEBUG] stop() called, running={self.running}, process={self.process is not None}")
        
        # Signal threads to stop first
        self.shutting_down = True
        
        if not self.running and self.process is None:
            print("[HRNET-DEBUG] Already stopped")
            return
        
        self.running = False
        
        try:
            if self.process is not None:
                # Send QUIT command with non-blocking write
                print("[HRNET-DEBUG] Sending QUIT command...")
                try:
                    with self.write_lock:
                        quit_cmd = struct.pack('<II', MAGIC_QUIT, 0)
                        # Use non-blocking write with short timeout
                        if self._write_with_timeout(quit_cmd, timeout=1.0):
                            print("[HRNET-DEBUG] QUIT sent successfully")
                        else:
                            print("[HRNET-DEBUG] QUIT write timeout, closing stdin")
                except (BrokenPipeError, OSError) as e:
                    print(f"[HRNET-DEBUG] QUIT send failed: {e}")
                
                # Close stdin to signal EOF to wrapper
                try:
                    self.process.stdin.close()
                except:
                    pass
            
            # Wait for reader thread to finish
            if self.reader_thread and self.reader_thread.is_alive():
                print("[HRNET-DEBUG] Waiting for reader thread...")
                self.reader_thread.join(timeout=2.0)
                if self.reader_thread.is_alive():
                    print("[HRNET-DEBUG] Reader thread still alive after timeout")
            
            # Wait for stderr thread
            if self.stderr_thread and self.stderr_thread.is_alive():
                self.stderr_thread.join(timeout=1.0)
            
            if self.process is not None:
                # Wait for process to exit gracefully
                print("[HRNET-DEBUG] Waiting for process to exit...")
                try:
                    self.process.wait(timeout=3.0)
                    print(f"[HRNET] Wrapper stopped (inferences: {self.inference_count}, errors: {self.errors})")
                except subprocess.TimeoutExpired:
                    print("[HRNET-DEBUG] Process wait timeout, terminating...")
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        print("[HRNET-DEBUG] Terminate timeout, killing...")
                        self.process.kill()
                        self.process.wait(timeout=2)
                    print("[HRNET-DEBUG] Process terminated")
            
            # Give NPU extra time to release resources
            time.sleep(0.5)
            
        except Exception as e:
            print(f"[HRNET-DEBUG] Exception in stop(): {e}")
            if self.process:
                try:
                    self.process.kill()
                    self.process.wait(timeout=1)
                except:
                    pass
        
        self.process = None
        self.reader_thread = None
        self.stderr_thread = None
        print("[HRNET-DEBUG] stop() complete")
    
    def infer(self, face_crop_rgb: np.ndarray) -> Optional[np.ndarray]:
        """
        Run HRNet inference and return raw heatmaps.
        
        IMPORTANT: Input must be preprocessed to 256x256 RGB before calling.
        Use preprocess_for_hrnet() from step5.py for proper padding + resize.
        
        Args:
            face_crop_rgb: Preprocessed face image as numpy array [256, 256, 3] RGB uint8
            
        Returns:
            Raw uint8 heatmaps [29, 64, 64] or None on error
        """
        if self.shutting_down:
            return None
        
        if not self.running or self.process is None:
            return None
        
        # Auto-restart after too many consecutive errors
        if self.consecutive_errors >= 5:
            print(f"[HRNET-DIAG] Too many consecutive errors ({self.consecutive_errors}), restarting wrapper...")
            self._restart_wrapper()
            if not self.running:
                return None
        
        t0 = time.time()
        
        try:
            # Validate input: must be 256x256 RGB (preprocessed externally)
            h, w = face_crop_rgb.shape[:2]
            if h != self.input_size or w != self.input_size:
                print(f"[HRNET-DIAG] Invalid input size: {w}x{h}, expected {self.input_size}x{self.input_size}")
                print(f"[HRNET-DIAG] Use preprocess_for_hrnet() before calling infer()")
                self.errors += 1
                self.consecutive_errors += 1
                return None
            
            # Convert RGB HWC to NCHW (transpose) - input is already 256x256
            img_nchw = np.transpose(face_crop_rgb, (2, 0, 1))  # [3, 256, 256]
            input_data = img_nchw.astype(np.uint8).tobytes()
            
            if self.shutting_down:
                return None
            
            # Prepare request
            header = struct.pack('<II', MAGIC_HRNT, INPUT_SIZE)
            request_data = header + input_data
            
            # Clear any stale responses from queue
            stale_count = 0
            while not self.response_queue.empty():
                try:
                    self.response_queue.get_nowait()
                    stale_count += 1
                except queue.Empty:
                    break
            if stale_count > 0:
                print(f"[HRNET-DIAG] Cleared {stale_count} stale responses from queue")
            
            # Send request with timeout (non-blocking)
            with self.write_lock:
                if self.shutting_down or self.process is None:
                    return None
                
                # Check if process alive
                if self.process.poll() is not None:
                    print(f"[HRNET-DIAG] Process dead before write, rc={self.process.returncode}")
                    self.last_error_reason = "process_dead_before_write"
                    self.errors += 1
                    self.consecutive_errors += 1
                    return None
                
                # Non-blocking write with 3s timeout
                if not self._write_with_timeout(request_data, timeout=3.0):
                    self.last_error_reason = "write_timeout"
                    self.errors += 1
                    self.consecutive_errors += 1
                    return None
            
            # Wait for response from queue (reader thread will put it there)
            try:
                response = self.response_queue.get(timeout=5.0)
            except queue.Empty:
                if not self.shutting_down:
                    print(f"[HRNET-DIAG] Response timeout (5s), infer_count={self.inference_count}")
                    self.last_error_reason = "response_timeout"
                    self.errors += 1
                    self.consecutive_errors += 1
                return None
            
            if self.shutting_down:
                return None
            
            # Parse response
            magic, size, payload = response
            
            if magic == 'ERROR':
                # Error from reader thread
                if not self.shutting_down:
                    print(f"[HRNET-DIAG] Reader error: {size}")
                    self.last_error_reason = f"reader_error:{size}"
                    self.errors += 1
                    self.consecutive_errors += 1
                return None
            
            if magic == MAGIC_FAIL:
                error_msg = payload.decode() if payload else "unknown"
                if not self.shutting_down:
                    print(f"[HRNET-DIAG] Wrapper returned FAIL: {error_msg}")
                    self.last_error_reason = f"wrapper_fail:{error_msg}"
                    self.errors += 1
                    self.consecutive_errors += 1
                return None
            
            if magic != MAGIC_OUTP or size != OUTPUT_SIZE:
                if not self.shutting_down:
                    print(f"[HRNET-DIAG] Invalid response: magic=0x{magic:08X}, size={size}")
                    self.last_error_reason = f"invalid_magic_0x{magic:08X}"
                    self.errors += 1
                    self.consecutive_errors += 1
                return None
            
            # Parse heatmaps
            heatmaps_raw = np.frombuffer(payload, dtype=np.uint8).reshape(
                self.num_landmarks, self.heatmap_size, self.heatmap_size)
            
            elapsed_ms = (time.time() - t0) * 1000
            self.inference_count += 1
            self.total_time_ms += elapsed_ms
            self.consecutive_errors = 0
            self.last_successful_inference = time.time()
            
            # Diagnostic: Log memory and stats every 50 inferences
            if self.inference_count % 50 == 0:
                mem_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
                avg_ms = self.total_time_ms / self.inference_count
                print(f"[HRNET-DIAG] Milestone #{self.inference_count}: "
                      f"mem={mem_mb:.0f}MB, avg={avg_ms:.1f}ms, errors={self.errors}")
            
            # Diagnostic: Log slow inferences
            if elapsed_ms > 200:
                print(f"[HRNET-DIAG] Slow inference: {elapsed_ms:.0f}ms (count={self.inference_count})")
            
            return heatmaps_raw
            
        except Exception as e:
            self.errors += 1
            self.consecutive_errors += 1
            if not self.shutting_down:
                print(f"[HRNET-DIAG] Exception: {type(e).__name__}: {e}")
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
    
    def _restart_wrapper(self):
        """Restart wrapper process after errors with graceful shutdown."""
        print("[HRNET] Restarting wrapper...")
        
        # Stop current wrapper gracefully (not kill!)
        self.running = False
        
        if self.process:
            try:
                # Try graceful shutdown first
                if self.process.poll() is None:
                    # Send QUIT command
                    try:
                        quit_cmd = struct.pack('<II', MAGIC_QUIT, 0)
                        self.process.stdin.write(quit_cmd)
                        self.process.stdin.flush()
                    except:
                        pass
                    
                    # Close stdin to ensure wrapper sees EOF
                    try:
                        self.process.stdin.close()
                    except:
                        pass
                    
                    # Wait for graceful exit
                    try:
                        self.process.wait(timeout=3.0)
                        print("[HRNET] Wrapper exited gracefully")
                    except subprocess.TimeoutExpired:
                        # If QUIT fails, terminate
                        print("[HRNET] Graceful shutdown failed, terminating...")
                        self.process.terminate()
                        try:
                            self.process.wait(timeout=2.0)
                        except:
                            self.process.kill()
                            self.process.wait(timeout=1.0)
            except Exception as e:
                print(f"[HRNET] Error stopping wrapper: {e}")
                try:
                    self.process.kill()
                except:
                    pass
            self.process = None
        
        # Wait for reader thread to stop
        if self.reader_thread and self.reader_thread.is_alive():
            self.reader_thread.join(timeout=2.0)
        self.reader_thread = None
        
        # Wait for stderr thread to stop  
        if self.stderr_thread and self.stderr_thread.is_alive():
            self.stderr_thread.join(timeout=1.0)
        self.stderr_thread = None
        
        # Clear queue
        while not self.response_queue.empty():
            try:
                self.response_queue.get_nowait()
            except queue.Empty:
                break
        
        # Give NPU time to fully release resources
        time.sleep(0.5)
        
        # Reset state
        self.shutting_down = False
        self.consecutive_errors = 0
        
        # Restart
        if self.start():
            print("[HRNET] Wrapper restarted successfully")
        else:
            print("[HRNET] ERROR: Failed to restart wrapper")
