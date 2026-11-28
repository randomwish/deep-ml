#include <cuda_runtime.h>
#include <cfloat>
#include <vector>

#define BLOCK_SIZE 16
__global__ void fused_softmax_kernel(const float* input, float* output, int rows, int cols) {
    // TODO: one block per row
    extern __shared__ float s_data[];
    // shared memory contains a block of threads, or a col-wide data thingy
    int row = blockIdx.x;
    int col = threadIdx.x;
    int idx = row * cols + col;
    int max = 0;
    float max_val;
    float summed_value;
    // 1) load row values into shared memory (identity = -FLT_MAX for max)
    s_data[col] = (col < cols) ? input[idx] : -FLT_MAX;
    // sync threads within the block
    __syncthreads();
    // 2) shared-memory max reduction
    for (int stride = blockDim.x / 2;
         stride > 0;
         stride >>= 1) {

        if (col < stride) {
            s_data[col] = fmaxf(
                s_data[idx],
                s_data[idx + stride]
            );
        }

        __syncthreads();
    }
    max_val = s_data[0];
    // this is the max col value across the given row

    // 3) expf(x - max); identity = 0 for sum
    // this is the exponentialed value for (input - max_j input)
    float exp_value = (col < cols) ? 
                        expf(input[idx] - max_val) : 0;
    s_data[col] = exp_value;
    __syncthreads();
    // 4) shared-memory sum reduction

    for (int stride = blockDim.x / 2;
         stride > 0;
         stride >>= 1) {

        if (col < stride) {
            s_data[col] += s_data[col + stride];
        }

        __syncthreads();
    }
    summed_value = s_data[0];

    // 5) write exp / sum for valid columns
    if (col < cols){
        output[idx] = exp_value / summed_value;

    }
}

void solve(const float* input, float* output, int rows, int cols) {
    // TODO: allocate device memory, copy in, launch kernel, copy out, free
    int M = rows; // number of rows
    int K = cols; // number of cols
    std::vector<float> h_input(M * K); // total number of elements
    std::vector<float> h_output(M * K);

    for (int i = 0; i < M ; i++) {
        for (int k = 0; k < K; k++) {
            h_input[i * K + k] = input[i * K + k];
        }
    }

    float *d_input, *d_output;
    cudaMalloc(&d_input, M * K * sizeof(float));
    cudaMalloc(&d_output, M * K * sizeof(float));

    cudaMemcpy(
        d_input,
        h_input.data(),
        M * K * sizeof(float),
        cudaMemcpyHostToDevice
    );


   int threads = 1;
    while (threads < cols) {
        threads *= 2;
    }

    dim3 blockDim(threads);
    dim3 gridDim(rows);
    fused_softmax_kernel<<<gridDim, blockDim, blockDim.x * sizeof(float)>>>(
        d_input, d_output, M, K
    );

    cudaMemcpy(
        output, d_output, M * K * sizeof(float),
        cudaMemcpyDeviceToHost
    );


    cudaFree(d_input);
    cudaFree(d_output);
    
}
