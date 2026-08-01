/*
 * ArcFace Wrapper - TFLite inference daemon for Qualcomm HTP (NPU) or CPU
 * 
 * Platform: Qualcomm QCS6490 / Hexagon 693
 * Model: ArcFace Full INT8 quantized (face embedding)
 * Input: int8[1,112,112,3] NHWC - 37632 bytes
 * Output: int8[1,512] embedding - 512 bytes
 * 
 * Quantization (from Netron):
 *   Input:  real = 0.0078125 * (q + 1)
 *   Output: real = 0.03912786766886711 * (q - 5)
 * 
 * Protocol (binary, stdin/stdout):
 *   Request:  MAGIC(4B) + SIZE(4B) + DATA
 *   Response: MAGIC(4B) + SIZE(4B) + DATA
 * 
 * Usage: 
 *   ./arcface_wrapper /path/to/arcface_full_int8.tflite         # HTP (NPU)
 *   ./arcface_wrapper /path/to/arcface_full_int8.tflite --cpu   # CPU only
 * 
 * Compilation:
 *   gcc -O3 -o arcface_wrapper arcface_wrapper.c -ldl -lpthread -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>
#include <signal.h>
#include <errno.h>
#include <dlfcn.h>
#include <math.h>

// ============================================================================
// CONSTANTS
// ============================================================================

// ArcFace model dimensions
#define INPUT_HEIGHT    112
#define INPUT_WIDTH     112
#define INPUT_CHANNELS  3
#define INPUT_SIZE      (INPUT_HEIGHT * INPUT_WIDTH * INPUT_CHANNELS)  // 37632 bytes (int8)

#define EMBEDDING_DIM   512
#define OUTPUT_SIZE     (EMBEDDING_DIM)  // 512 bytes (int8)

// Output buffer size for dequantized + L2-normalized float32 embedding
#define OUTPUT_FLOAT_SIZE (EMBEDDING_DIM * 4)  // 2048 bytes (float32)

// Protocol magic values (little-endian)
#define MAGIC_ARFC   0x43465241   // "ARFC" - inference request
#define MAGIC_QUIT   0x54495551   // "QUIT" - shutdown
#define MAGIC_PING   0x474E4950   // "PING" - health check
#define MAGIC_OUTP   0x5054554F   // "OUTP" - output response
#define MAGIC_PONG   0x474E4F50   // "PONG" - ping response
#define MAGIC_FAIL   0x4C494146   // "FAIL" - error response

// Quantization parameters (from Netron analysis)
// Input:  real = 0.0078125 * (q + 1)  =>  scale=0.0078125, zero_point=-1
// Output: real = 0.03912786766886711 * (q - 5)  =>  scale=0.03912787, zero_point=5
#define INPUT_SCALE       0.0078125f
#define INPUT_ZERO_POINT  (-1)
#define OUTPUT_SCALE      0.03912786766886711f
#define OUTPUT_ZERO_POINT 5

// ============================================================================
// TFLite C API Types (no headers available)
// ============================================================================

typedef struct TfLiteModel TfLiteModel;
typedef struct TfLiteInterpreterOptions TfLiteInterpreterOptions;
typedef struct TfLiteInterpreter TfLiteInterpreter;
typedef struct TfLiteDelegate TfLiteDelegate;
typedef struct TfLiteTensor TfLiteTensor;

typedef enum {
    kTfLiteOk = 0,
    kTfLiteError = 1
} TfLiteStatus;

// ============================================================================
// Function Pointer Types
// ============================================================================

typedef TfLiteModel* (*TfLiteModelCreateFromFile_t)(const char*);
typedef void (*TfLiteModelDelete_t)(TfLiteModel*);
typedef TfLiteInterpreterOptions* (*TfLiteInterpreterOptionsCreate_t)(void);
typedef void (*TfLiteInterpreterOptionsDelete_t)(TfLiteInterpreterOptions*);
typedef void (*TfLiteInterpreterOptionsAddDelegate_t)(TfLiteInterpreterOptions*, TfLiteDelegate*);
typedef void (*TfLiteInterpreterOptionsSetNumThreads_t)(TfLiteInterpreterOptions*, int32_t);
typedef TfLiteInterpreter* (*TfLiteInterpreterCreate_t)(const TfLiteModel*, const TfLiteInterpreterOptions*);
typedef void (*TfLiteInterpreterDelete_t)(TfLiteInterpreter*);
typedef TfLiteStatus (*TfLiteInterpreterAllocateTensors_t)(TfLiteInterpreter*);
typedef TfLiteStatus (*TfLiteInterpreterInvoke_t)(TfLiteInterpreter*);
typedef TfLiteTensor* (*TfLiteInterpreterGetInputTensor_t)(TfLiteInterpreter*, int32_t);
typedef const TfLiteTensor* (*TfLiteInterpreterGetOutputTensor_t)(const TfLiteInterpreter*, int32_t);
typedef void* (*TfLiteTensorData_t)(const TfLiteTensor*);
typedef size_t (*TfLiteTensorByteSize_t)(const TfLiteTensor*);

// QNN Delegate - uses plugin API
typedef TfLiteDelegate* (*PluginCreateDelegate_t)(
    const char** options_keys,
    const char** options_values,
    size_t num_options,
    void (*report_error)(const char*)
);
typedef void (*PluginDestroyDelegate_t)(TfLiteDelegate*);

// ============================================================================
// Global State
// ============================================================================

static void* g_tflite_handle = NULL;
static void* g_qnn_handle = NULL;

static TfLiteModel* g_model = NULL;
static TfLiteDelegate* g_delegate = NULL;
static TfLiteInterpreterOptions* g_options = NULL;
static TfLiteInterpreter* g_interpreter = NULL;

static int8_t* g_input_data = NULL;       // int8 input for Full INT8 model
static const int8_t* g_output_data = NULL; // int8 output for Full INT8 model
static size_t g_input_size = 0;
static size_t g_output_size = 0;

// Buffer for dequantized + L2-normalized float32 embedding
static float g_embedding_float[EMBEDDING_DIM];

static volatile int g_running = 1;

// Mode flag
static int g_use_cpu = 0;

// Function pointers
static TfLiteModelCreateFromFile_t pTfLiteModelCreateFromFile;
static TfLiteModelDelete_t pTfLiteModelDelete;
static TfLiteInterpreterOptionsCreate_t pTfLiteInterpreterOptionsCreate;
static TfLiteInterpreterOptionsDelete_t pTfLiteInterpreterOptionsDelete;
static TfLiteInterpreterOptionsAddDelegate_t pTfLiteInterpreterOptionsAddDelegate;
static TfLiteInterpreterOptionsSetNumThreads_t pTfLiteInterpreterOptionsSetNumThreads;
static TfLiteInterpreterCreate_t pTfLiteInterpreterCreate;
static TfLiteInterpreterDelete_t pTfLiteInterpreterDelete;
static TfLiteInterpreterAllocateTensors_t pTfLiteInterpreterAllocateTensors;
static TfLiteInterpreterInvoke_t pTfLiteInterpreterInvoke;
static TfLiteInterpreterGetInputTensor_t pTfLiteInterpreterGetInputTensor;
static TfLiteInterpreterGetOutputTensor_t pTfLiteInterpreterGetOutputTensor;
static TfLiteTensorData_t pTfLiteTensorData;
static TfLiteTensorByteSize_t pTfLiteTensorByteSize;

static PluginCreateDelegate_t pPluginCreateDelegate;
static PluginDestroyDelegate_t pPluginDestroyDelegate;

// Statistics
static uint64_t g_inference_count = 0;

// ============================================================================
// Helper Functions
// ============================================================================

static void delegate_error_reporter(const char* msg) {
    fprintf(stderr, "[DELEGATE ERROR] %s\n", msg);
}

static int read_exact(int fd, void* buf, size_t count) {
    size_t total = 0;
    while (total < count) {
        ssize_t n = read(fd, (char*)buf + total, count - total);
        if (n <= 0) {
            if (n == 0) return -1;  // EOF
            if (errno == EINTR) continue;
            return -1;
        }
        total += n;
    }
    return 0;
}

static int write_exact(int fd, const void* buf, size_t count) {
    size_t total = 0;
    while (total < count) {
        ssize_t n = write(fd, (const char*)buf + total, count - total);
        if (n <= 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        total += n;
    }
    return 0;
}

static void send_response(uint32_t magic, const void* data, uint32_t size) {
    write_exact(STDOUT_FILENO, &magic, 4);
    write_exact(STDOUT_FILENO, &size, 4);
    if (size > 0 && data != NULL) {
        write_exact(STDOUT_FILENO, data, size);
    }
}

static void send_error(const char* msg) {
    uint32_t len = strlen(msg);
    send_response(MAGIC_FAIL, msg, len);
}

// ============================================================================
// Postprocessing: Dequantize INT8 -> Float32 + L2 Normalize
// ============================================================================

static void postprocess_embedding(void) {
    // === DIAGNOSTIC: Raw INT8 output statistics ===
    int8_t min_q = 127, max_q = -128;
    int64_t sum_q = 0;
    int histogram[256] = {0};  // For distribution analysis
    
    for (int i = 0; i < EMBEDDING_DIM; i++) {
        int8_t q = g_output_data[i];
        if (q < min_q) min_q = q;
        if (q > max_q) max_q = q;
        sum_q += q;
        histogram[(uint8_t)q]++;  // Cast to unsigned for indexing
    }
    
    float mean_q = (float)sum_q / EMBEDDING_DIM;
    
    // Count values near zero_point (potential collapse indicator)
    int near_zp_count = 0;
    for (int i = OUTPUT_ZERO_POINT - 3; i <= OUTPUT_ZERO_POINT + 3; i++) {
        if (i >= -128 && i <= 127) {
            near_zp_count += histogram[(uint8_t)(int8_t)i];
        }
    }
    
    fprintf(stderr, "[DIAG] Raw INT8: min=%d, max=%d, mean=%.1f, near_zp=%d/512 (zp=%d)\n", 
            min_q, max_q, mean_q, near_zp_count, OUTPUT_ZERO_POINT);
    
    // Step 1: Dequantize INT8 to Float32
    // Formula: real = scale * (q - zero_point)
    //          real = 0.03912786766886711 * (q - 5)
    for (int i = 0; i < EMBEDDING_DIM; i++) {
        int8_t q = g_output_data[i];
        g_embedding_float[i] = OUTPUT_SCALE * ((float)q - (float)OUTPUT_ZERO_POINT);
    }
    
    // === DIAGNOSTIC: Pre-L2 norm statistics ===
    float pre_min = 1e9f, pre_max = -1e9f, pre_sum = 0.0f;
    for (int i = 0; i < EMBEDDING_DIM; i++) {
        if (g_embedding_float[i] < pre_min) pre_min = g_embedding_float[i];
        if (g_embedding_float[i] > pre_max) pre_max = g_embedding_float[i];
        pre_sum += g_embedding_float[i];
    }
    
    // Step 2: L2 Normalize (required for cosine similarity in ArcFace)
    float norm_sq = 0.0f;
    for (int i = 0; i < EMBEDDING_DIM; i++) {
        norm_sq += g_embedding_float[i] * g_embedding_float[i];
    }
    
    float norm = sqrtf(norm_sq);
    
    fprintf(stderr, "[DIAG] Pre-L2: min=%.4f, max=%.4f, sum=%.4f, norm=%.4f\n", 
            pre_min, pre_max, pre_sum, norm);
    
    if (norm > 1e-10f) {
        float inv_norm = 1.0f / norm;
        for (int i = 0; i < EMBEDDING_DIM; i++) {
            g_embedding_float[i] *= inv_norm;
        }
    }
    
    // === DIAGNOSTIC: Post-L2 statistics (first 10 values) ===
    if (g_inference_count < 5) {
        fprintf(stderr, "[DIAG] First 10 embedding values: ");
        for (int i = 0; i < 10; i++) {
            fprintf(stderr, "%.4f ", g_embedding_float[i]);
        }
        fprintf(stderr, "\n");
    }
}

// ============================================================================
// Initialization
// ============================================================================

static int load_tflite_library(void) {
    g_tflite_handle = dlopen("/usr/lib/libtensorflowlite_c.so", RTLD_NOW);
    if (!g_tflite_handle) {
        fprintf(stderr, "[ERROR] Cannot load libtensorflowlite_c.so: %s\n", dlerror());
        return -1;
    }
    
    #define LOAD_SYM(name) \
        p##name = (name##_t)dlsym(g_tflite_handle, #name); \
        if (!p##name) { \
            fprintf(stderr, "[ERROR] Cannot find symbol: %s\n", #name); \
            return -1; \
        }
    
    LOAD_SYM(TfLiteModelCreateFromFile);
    LOAD_SYM(TfLiteModelDelete);
    LOAD_SYM(TfLiteInterpreterOptionsCreate);
    LOAD_SYM(TfLiteInterpreterOptionsDelete);
    LOAD_SYM(TfLiteInterpreterOptionsAddDelegate);
    LOAD_SYM(TfLiteInterpreterCreate);
    LOAD_SYM(TfLiteInterpreterDelete);
    LOAD_SYM(TfLiteInterpreterAllocateTensors);
    LOAD_SYM(TfLiteInterpreterInvoke);
    LOAD_SYM(TfLiteInterpreterGetInputTensor);
    LOAD_SYM(TfLiteInterpreterGetOutputTensor);
    LOAD_SYM(TfLiteTensorData);
    LOAD_SYM(TfLiteTensorByteSize);
    
    #undef LOAD_SYM
    
    // Optional: SetNumThreads (may not exist in all builds)
    pTfLiteInterpreterOptionsSetNumThreads = (TfLiteInterpreterOptionsSetNumThreads_t)
        dlsym(g_tflite_handle, "TfLiteInterpreterOptionsSetNumThreads");
    
    fprintf(stderr, "[OK] TFLite library loaded\n");
    return 0;
}

static int load_qnn_delegate(void) {
    if (g_use_cpu) {
        fprintf(stderr, "[OK] CPU mode - skipping QNN delegate\n");
        return 0;
    }
    
    g_qnn_handle = dlopen("/usr/lib/libQnnTFLiteDelegate.so", RTLD_NOW);
    if (!g_qnn_handle) {
        fprintf(stderr, "[ERROR] Cannot load libQnnTFLiteDelegate.so: %s\n", dlerror());
        return -1;
    }
    
    pPluginCreateDelegate = (PluginCreateDelegate_t)dlsym(g_qnn_handle, "tflite_plugin_create_delegate");
    pPluginDestroyDelegate = (PluginDestroyDelegate_t)dlsym(g_qnn_handle, "tflite_plugin_destroy_delegate");
    
    if (!pPluginCreateDelegate) {
        fprintf(stderr, "[ERROR] Cannot find tflite_plugin_create_delegate\n");
        return -1;
    }
    
    // Create delegate with HTP backend
    const char* keys[] = {"backend_type"};
    const char* values[] = {"htp"};
    
    g_delegate = pPluginCreateDelegate(keys, values, 1, delegate_error_reporter);
    if (!g_delegate) {
        fprintf(stderr, "[ERROR] Cannot create QNN HTP delegate\n");
        return -1;
    }
    
    fprintf(stderr, "[OK] QNN HTP delegate created\n");
    return 0;
}

static int init_interpreter(const char* model_path) {
    // Load model
    g_model = pTfLiteModelCreateFromFile(model_path);
    if (!g_model) {
        fprintf(stderr, "[ERROR] Cannot load model: %s\n", model_path);
        return -1;
    }
    fprintf(stderr, "[OK] Model loaded: %s\n", model_path);
    
    // Create interpreter options
    g_options = pTfLiteInterpreterOptionsCreate();
    
    if (g_use_cpu) {
        // CPU mode: set number of threads
        if (pTfLiteInterpreterOptionsSetNumThreads) {
            pTfLiteInterpreterOptionsSetNumThreads(g_options, 4);
            fprintf(stderr, "[OK] CPU mode: using 4 threads\n");
        }
    } else {
        // HTP mode: add delegate
        pTfLiteInterpreterOptionsAddDelegate(g_options, g_delegate);
    }
    
    // Create interpreter
    g_interpreter = pTfLiteInterpreterCreate(g_model, g_options);
    if (!g_interpreter) {
        fprintf(stderr, "[ERROR] Cannot create interpreter\n");
        return -1;
    }
    fprintf(stderr, "[OK] Interpreter created\n");
    
    // Allocate tensors
    if (g_use_cpu) {
        fprintf(stderr, "[..] Allocating tensors (CPU)...\n");
    } else {
        fprintf(stderr, "[..] Allocating tensors (HTP init)...\n");
    }
    
    if (pTfLiteInterpreterAllocateTensors(g_interpreter) != kTfLiteOk) {
        fprintf(stderr, "[ERROR] Cannot allocate tensors\n");
        return -1;
    }
    fprintf(stderr, "[OK] Tensors allocated\n");
    
    // Get input/output tensor pointers
    TfLiteTensor* input_tensor = pTfLiteInterpreterGetInputTensor(g_interpreter, 0);
    const TfLiteTensor* output_tensor = pTfLiteInterpreterGetOutputTensor(g_interpreter, 0);
    
    g_input_data = (int8_t*)pTfLiteTensorData(input_tensor);
    g_output_data = (const int8_t*)pTfLiteTensorData(output_tensor);  // int8 output for Full INT8
    g_input_size = pTfLiteTensorByteSize(input_tensor);
    g_output_size = pTfLiteTensorByteSize(output_tensor);
    
    fprintf(stderr, "[OK] Input: %zu bytes (expected %d), Output: %zu bytes (expected %d)\n", 
            g_input_size, INPUT_SIZE, g_output_size, OUTPUT_SIZE);
    
    // Verify sizes
    if (g_input_size != INPUT_SIZE) {
        fprintf(stderr, "[WARN] Input size mismatch! Expected %d, got %zu\n", INPUT_SIZE, g_input_size);
    }
    if (g_output_size != OUTPUT_SIZE) {
        fprintf(stderr, "[WARN] Output size mismatch! Expected %d, got %zu\n", OUTPUT_SIZE, g_output_size);
    }
    
    return 0;
}

// ============================================================================
// Cleanup
// ============================================================================

static void cleanup(void) {
    fprintf(stderr, "[..] Cleanup...\n");
    
    // Close stdout/stdin first to signal parent we're done
    fflush(stdout);
    fflush(stderr);
    
    if (g_interpreter) {
        pTfLiteInterpreterDelete(g_interpreter);
        g_interpreter = NULL;
    }
    
    if (g_options) {
        pTfLiteInterpreterOptionsDelete(g_options);
        g_options = NULL;
    }
    
    if (g_delegate && pPluginDestroyDelegate) {
        pPluginDestroyDelegate(g_delegate);
        g_delegate = NULL;
        // Give NPU time to fully release resources before unloading library
        usleep(200000);  // 200ms
    }
    
    if (g_model) {
        pTfLiteModelDelete(g_model);
        g_model = NULL;
    }
    
    // Give libraries time to finish cleanup before unloading
    usleep(100000);  // 100ms
    
    if (g_qnn_handle) {
        dlclose(g_qnn_handle);
        g_qnn_handle = NULL;
    }
    
    if (g_tflite_handle) {
        dlclose(g_tflite_handle);
        g_tflite_handle = NULL;
    }
    
    fprintf(stderr, "[OK] Cleanup complete (total inferences: %lu)\n", g_inference_count);
}

static void signal_handler(int sig) {
    (void)sig;
    g_running = 0;
}

// ============================================================================
// Main Loop
// ============================================================================

static int run_inference(void) {
    if (pTfLiteInterpreterInvoke(g_interpreter) != kTfLiteOk) {
        return -1;
    }
    g_inference_count++;
    return 0;
}

static void main_loop(void) {
    uint32_t magic, size;
    
    fprintf(stderr, "[OK] Ready - waiting for requests\n");
    
    // NOTE: Do NOT write anything to stdout except protocol messages!
    // Python waits for "[OK] Ready" on stderr to detect readiness.
    
    while (g_running) {
        // Read magic (4 bytes)
        if (read_exact(STDIN_FILENO, &magic, 4) != 0) {
            // EOF or error - parent closed pipe
            break;
        }
        
        switch (magic) {
            case MAGIC_QUIT:
                fprintf(stderr, "[INFO] Received QUIT\n");
                g_running = 0;
                break;
            
            case MAGIC_PING:
                send_response(MAGIC_PONG, NULL, 0);
                break;
            
            case MAGIC_ARFC:
                // Read size
                if (read_exact(STDIN_FILENO, &size, 4) != 0) {
                    send_error("Failed to read size");
                    break;
                }
                
                // Verify size
                if (size != INPUT_SIZE) {
                    char errmsg[64];
                    snprintf(errmsg, sizeof(errmsg), "Invalid input size: %u (expected %d)", size, INPUT_SIZE);
                    send_error(errmsg);
                    
                    // Drain remaining data
                    uint8_t drain[1024];
                    size_t remaining = size;
                    while (remaining > 0) {
                        size_t chunk = remaining < sizeof(drain) ? remaining : sizeof(drain);
                        if (read_exact(STDIN_FILENO, drain, chunk) != 0) break;
                        remaining -= chunk;
                    }
                    break;
                }
                
                // Read input data directly into tensor
                // Note: input is int8, we read as bytes
                if (read_exact(STDIN_FILENO, g_input_data, size) != 0) {
                    send_error("Failed to read input data");
                    break;
                }
                
                // === DIAGNOSTIC: Input statistics (first inference only) ===
                if (g_inference_count == 0) {
                    int8_t in_min = 127, in_max = -128;
                    int64_t in_sum = 0;
                    for (int i = 0; i < INPUT_SIZE; i++) {
                        if (g_input_data[i] < in_min) in_min = g_input_data[i];
                        if (g_input_data[i] > in_max) in_max = g_input_data[i];
                        in_sum += g_input_data[i];
                    }
                    fprintf(stderr, "[DIAG] Input INT8: min=%d, max=%d, mean=%.1f\n", 
                            in_min, in_max, (float)in_sum / INPUT_SIZE);
                }
                
                // Run inference
                if (run_inference() != 0) {
                    send_error("Inference failed");
                    break;
                }
                
                // Postprocess: dequantize INT8 -> float32 + L2 normalize
                postprocess_embedding();
                
                // Send output embedding (float32[512] = 2048 bytes)
                send_response(MAGIC_OUTP, g_embedding_float, OUTPUT_FLOAT_SIZE);
                break;
            
            default:
                fprintf(stderr, "[WARN] Unknown magic: 0x%08X\n", magic);
                send_error("Unknown command");
                break;
        }
    }
}

// ============================================================================
// Entry Point
// ============================================================================

int main(int argc, char* argv[]) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <arcface_model.tflite> [--cpu]\n", argv[0]);
        fprintf(stderr, "  --cpu   Run on CPU instead of HTP (NPU)\n");
        return 1;
    }
    
    const char* model_path = argv[1];
    
    // Check for --cpu flag
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--cpu") == 0) {
            g_use_cpu = 1;
        }
    }
    
    fprintf(stderr, "===========================================\n");
    fprintf(stderr, " ArcFace Wrapper - TFLite %s Inference\n", g_use_cpu ? "CPU" : "HTP");
    fprintf(stderr, " Model Type: Full INT8\n");
    fprintf(stderr, "===========================================\n");
    fprintf(stderr, " Model: %s\n", model_path);
    fprintf(stderr, " Backend: %s\n", g_use_cpu ? "CPU (4 threads)" : "HTP (NPU)");
    fprintf(stderr, " Input: %d bytes (int8[1,%d,%d,%d] NHWC)\n", 
            INPUT_SIZE, INPUT_HEIGHT, INPUT_WIDTH, INPUT_CHANNELS);
    fprintf(stderr, " Output: %d bytes (int8[1,%d] embedding)\n", 
            OUTPUT_SIZE, EMBEDDING_DIM);
    fprintf(stderr, " Response: %d bytes (float32[1,%d] after dequant+L2norm)\n",
            OUTPUT_FLOAT_SIZE, EMBEDDING_DIM);
    fprintf(stderr, " Quantization:\n");
    fprintf(stderr, "   Input:  real = %.7f * (q - (%d))\n", INPUT_SCALE, -INPUT_ZERO_POINT);
    fprintf(stderr, "   Output: real = %.11f * (q - %d)\n", OUTPUT_SCALE, OUTPUT_ZERO_POINT);
    fprintf(stderr, "===========================================\n\n");
    
    // Setup signal handlers
    signal(SIGINT, signal_handler);
    signal(SIGTERM, signal_handler);
    signal(SIGPIPE, SIG_IGN);  // Ignore broken pipe
    
    // Initialize
    if (load_tflite_library() != 0) {
        return 1;
    }
    
    if (load_qnn_delegate() != 0) {
        cleanup();
        return 1;
    }
    
    if (init_interpreter(model_path) != 0) {
        cleanup();
        return 1;
    }
    
    // Run main loop
    main_loop();
    
    // Cleanup
    cleanup();
    
    fprintf(stderr, "[OK] Exiting\n");
    return 0;
}
