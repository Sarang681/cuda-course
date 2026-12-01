// Module 9 · Four-stream copy/compute pipeline, cross-stream events, and a CUDA Graph.
// Profile it with: nsys profile -o streams --stats=true ./m09-streams/streams
// See course/m09-streams.md.

#include "cuda_check.cuh"

__global__ void process(float* x, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        x[i] = sqrtf(x[i]) * 2.0f + 1.0f;
}
__global__ void small_kernel(float* x, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) x[i] += 1.0f; }

int main() {
    const int n = 1 << 26;
    const int n_streams = 4;
    const int chunk = n / n_streams;                     // assume n divides evenly
    const size_t chunk_bytes = chunk * sizeof(float);

    float* h_data;                                       // must be pinned, or the copies can't overlap
    CUDA_CHECK(cudaMallocHost(&h_data, n * sizeof(float)));
    for (int i = 0; i < n; ++i) h_data[i] = (float)i;
    float* d_data;
    CUDA_CHECK(cudaMalloc(&d_data, n * sizeof(float)));

    cudaStream_t streams[n_streams];
    for (int s = 0; s < n_streams; ++s) CUDA_CHECK(cudaStreamCreate(&streams[s]));

    for (int s = 0; s < n_streams; ++s) {
        int off = s * chunk;
        // Within a stream these three run in order; different streams can overlap.
        CUDA_CHECK(cudaMemcpyAsync(d_data + off, h_data + off, chunk_bytes, cudaMemcpyHostToDevice, streams[s]));
        process<<<(chunk + 255) / 256, 256, 0, streams[s]>>>(d_data + off, chunk);
        CUDA_CHECK(cudaMemcpyAsync(h_data + off, d_data + off, chunk_bytes, cudaMemcpyDeviceToHost, streams[s]));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // Cross-stream dependency: streams[1] waits for everything queued on streams[0] so far.
    cudaEvent_t done;
    CUDA_CHECK(cudaEventCreate(&done));
    CUDA_CHECK(cudaEventRecord(done, streams[0]));
    CUDA_CHECK(cudaStreamWaitEvent(streams[1], done, 0));

    // CUDA Graph: record 20 small launches once, then replay them with a single launch call.
    cudaStream_t stream = streams[2];
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    int threads = 256, blocks = (n + threads - 1) / threads;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int k = 0; k < 20; ++k) small_kernel<<<blocks, threads, 0, stream>>>(d_data, n);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    for (int rep = 0; rep < 100; ++rep) CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int s = 0; s < n_streams; ++s) CUDA_CHECK(cudaStreamDestroy(streams[s]));
    CUDA_CHECK(cudaFreeHost(h_data));
    CUDA_CHECK(cudaFree(d_data));
    printf("done\n");
}
