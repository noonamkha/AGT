import torch

# Define a helper to check
def run_attention(q, k, v):
    # Try to force FlashAttention
    try:
        with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=False, enable_mem_efficient=False):
            output = torch.nn.functional.scaled_dot_product_attention(q, k, v)
            print("Success: FlashAttention was used.")
            return output
    except RuntimeError as e:
        print(f"Failure: FlashAttention not available. Error: {e}")

# Example Input (Must be on GPU and fp16/bf16)
device = 'cuda'
dtype = torch.float16 # or torch.bfloat16

if torch.cuda.is_available():
    q = torch.randn(32, 8, 128, 64, device=device, dtype=dtype)
    k = torch.randn(32, 8, 128, 64, device=device, dtype=dtype)
    v = torch.randn(32, 8, 128, 64, device=device, dtype=dtype)
    
    run_attention(q, k, v)
else:
    print("CUDA not available.")