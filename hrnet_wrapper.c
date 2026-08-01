/*
 * HRNet Wrapper - TFLite inference daemon for Qualcomm HTP (NPU)
 * 
 * Platform: Qualcomm QCS6490 / Hexagon 693
 * Model: HRNetFace 29 landmarks (COFW dataset)
 * Input: uint8[1,3,256,256] NCHW - 196608 bytes
 * Output: uint8[1,29,64,64] heatmaps - 118784 bytes
 * 
 * Protocol (binary, stdin/stdout):
 *   Request:  MAGIC(4B) + SIZE(4B) + DATA
 *   Response: MAGIC(4B) + SIZE(4B) + DATA
 * 
 * Usage: ./hrnet_wrapper /path/to/model.tflite
 * 
 * Compilation:
 *   gcc -O3 -o hrnet_wrapper hrnet_wrapper.c -ldl -lpthread
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>
#include <signal.h>
#include <errno.h>
#include <dlfcn.h>

// ============================================================================
// CONSTANTS
// ============================================================================

#define INPUT_SIZE   196608   // 1 * 3 * 256 * 256
#define OUTPUT_SIZE  118784   // 1 * 29 * 64 * 64

// Protocol magic values (little-endian)
#define MAGIC_HRNT   0x544E5248   // "HRNT" - inference request
#define MAGIC_QUIT   0x54495551   // "QUIT" - shutdown
#define MAGIC_PING   0x474E4950   // "PING" - health check
#define MAGIC_OUTP   0x5054554F   // "OUTP" - output response
#define MAGIC_PONG   0x474E4F50   // "PONG" - ping response
#define MAGIC_FAIL   0x4C494146   // "FAIL" - error response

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

static uint8_t* g_input_data = NULL;
static const uint8_t* g_output_data = NULL;
static size_t g_input_size = 0;
static size_t g_output_size = 0;

static volatile int g_running = 1;

// Function pointers
static TfLiteModelCreateFromFile_t pTfLiteModelCreateFromFile;
static TfLiteModelDelete_t pTfLiteModelDelete;
static TfLiteInterpreterOptionsCreate_t pTfLiteInterpreterOptionsCreate;
static TfLiteInterpreterOptionsDelete_t pTfLiteInterpreterOptionsDelete;
static TfLiteInterpreterOptionsAddDelegate_t pTfLiteInterpreterOptionsAddDelegate;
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
    
    fprintf(stderr, "[OK] TFLite library loaded\n");
    return 0;
}

static int load_qnn_delegate(void) {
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
    
    // Create interpreter options with delegate
    g_options = pTfLiteInterpreterOptionsCreate();
    pTfLiteInterpreterOptionsAddDelegate(g_options, g_delegate);
    
    // Create interpreter
    g_interpreter = pTfLiteInterpreterCreate(g_model, g_options);
    if (!g_interpreter) {
        fprintf(stderr, "[ERROR] Cannot create interpreter\n");
        return -1;
    }
    fprintf(stderr, "[OK] Interpreter created\n");
    
    // Allocate tensors (this triggers HTP initialization ~3s)
    fprintf(stderr, "[..] Allocating tensors (HTP init)...\n");
    if (pTfLiteInterpreterAllocateTensors(g_interpreter) != kTfLiteOk) {
        fprintf(stderr, "[ERROR] Cannot allocate tensors\n");
        return -1;
    }
    fprintf(stderr, "[OK] Tensors allocated\n");
    
    // Get input/output tensor pointers
    TfLiteTensor* input_tensor = pTfLiteInterpreterGetInputTensor(g_interpreter, 0);
    const TfLiteTensor* output_tensor = pTfLiteInterpreterGetOutputTensor(g_interpreter, 0);
    
    g_input_data = (uint8_t*)pTfLiteTensorData(input_tensor);
    g_output_data = (const uint8_t*)pTfLiteTensorData(output_tensor);
    g_input_size = pTfLiteTensorByteSize(input_tensor);
    g_output_size = pTfLiteTensorByteSize(output_tensor);
    
    fprintf(stderr, "[OK] Input: %zu bytes, Output: %zu bytes\n", g_input_size, g_output_size);
    
    // Verify sizes
    if (g_input_size != INPUT_SIZE) {
        fprintf(stderr, "[WARN] Expected input %d, got %zu\n", INPUT_SIZE, g_input_size);
    }
    if (g_output_size != OUTPUT_SIZE) {
        fprintf(stderr, "[WARN] Expected output %d, got %zu\n", OUTPUT_SIZE, g_output_size);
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
    
    fprintf(stderr, "[OK] Cleanup complete\n");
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
            
            case MAGIC_HRNT:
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
                if (read_exact(STDIN_FILENO, g_input_data, size) != 0) {
                    send_error("Failed to read input data");
                    break;
                }
                
                // Run inference
                if (run_inference() != 0) {
                    send_error("Inference failed");
                    break;
                }
                
                // Send output
                send_response(MAGIC_OUTP, g_output_data, g_output_size);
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
        fprintf(stderr, "Usage: %s <model.tflite>\n", argv[0]);
        return 1;
    }
    
    const char* model_path = argv[1];
    
    fprintf(stderr, "===========================================\n");
    fprintf(stderr, " HRNet Wrapper - TFLite HTP Inference\n");
    fprintf(stderr, "===========================================\n");
    fprintf(stderr, " Model: %s\n", model_path);
    fprintf(stderr, " Input: %d bytes (NCHW uint8)\n", INPUT_SIZE);
    fprintf(stderr, " Output: %d bytes (29 heatmaps 64x64)\n", OUTPUT_SIZE);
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
