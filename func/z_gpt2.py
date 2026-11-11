import torch
import torch.nn as nn
from torch.nn import functional as F
from transformers import GPT2LMHeadModel, GPT2Tokenizer

class TransformerMapper(nn.Module):
    """
    The Mapping Network: Maps the 1D CLIP embedding to a sequence of vectors
    that acts as the 'prefix' for the language model.
    """
    def __init__(self, dim_clip: int, dim_embedding: int, prefix_length: int, clip_length: int, num_layers: int = 8):
        super(TransformerMapper, self).__init__()
        self.prefix_length = prefix_length
        
        # Project CLIP embedding to GPT embedding dimension
        self.linear = nn.Linear(dim_clip, clip_length * dim_embedding)
        
        # Learnable prefix placeholder
        self.prefix_const = nn.Parameter(torch.randn(prefix_length, dim_embedding), requires_grad=True)
        
        # Transformer Encoder to process the prefix
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=dim_embedding, nhead=8, batch_first=True),
            num_layers=num_layers
        )

    def forward(self, x):
        # x shape: (batch_size, dim_clip)
        
        # 1. Project CLIP embedding and reshape
        # We assume clip_length is small (often 10 or 40 in the paper)
        x = self.linear(x).view(x.shape[0], -1, self.transformer.layers[0].linear1.in_features) 
        
        # 2. Prepare the prefix sequence
        # Expand the learnable constant to match batch size
        prefix = self.prefix_const.unsqueeze(0).expand(x.shape[0], *self.prefix_const.shape)
        
        # 3. Concatenate projected CLIP embed with learnable prefix
        # This allows the transformer to attend to the CLIP info to update the prefix
        inputs = torch.cat((x, prefix), dim=1)
        
        # 4. Pass through Transformer
        out = self.transformer(inputs)
        
        # 5. Return only the suffix part (the new prefix for GPT) 
        # The paper usually takes the last `prefix_length` tokens as the prompt
        return out[:, -self.prefix_length:]

class ClipCapModel(nn.Module):
    def __init__(self, prefix_length: int = 10, clip_length: int = 10, 
                 prefix_size: int = 512, num_layers: int = 8, 
                 gpt_type: str = 'gpt2', normalize_prefix: bool = False):
        super(ClipCapModel, self).__init__()
        
        self.prefix_length = prefix_length
        
        # Load GPT-2
        self.gpt = GPT2LMHeadModel.from_pretrained(gpt_type)
        self.gpt_embedding_size = self.gpt.transformer.wte.weight.shape[1]
        
        # Initialize Mapping Network
        # prefix_size is the dimension of the CLIP embedding (e.g., 512 for ViT-B/32, 768 for RN50x4)
        self.clip_project = TransformerMapper(
            dim_clip=prefix_size,
            dim_embedding=self.gpt_embedding_size,
            prefix_length=prefix_length,
            clip_length=clip_length,
            num_layers=num_layers
        )
        
        self.normalize_prefix = normalize_prefix

    def get_dummy_token(self, batch_size, device):
        return torch.zeros(batch_size, self.prefix_length, dtype=torch.long, device=device)

    def forward(self, tokens, mask, prefix_embed):
        """
        Args:
            tokens: (batch_size, seq_len) - Tokenized captions
            mask: (batch_size, seq_len) - Attention mask for captions
            prefix_embed: (batch_size, dim_clip) - Pre-computed CLIP embeddings
        """
        
        # 1. Generate Prefix Embeddings from CLIP vector
        # (batch_size, dim_clip) -> (batch_size, prefix_length, gpt_dim)
        projected_prefix = self.clip_project(prefix_embed).float()
        
        if self.normalize_prefix:
             projected_prefix = projected_prefix / projected_prefix.norm(2, -1)

        # 2. Get Embeddings for the caption text
        embedding_text = self.gpt.transformer.wte(tokens)

        # 3. Concatenate Prefix + Caption
        embedding_cat = torch.cat((projected_prefix, embedding_text), dim=1)

        # 4. Concatenate Mask (Prefix is always visible, so we add 1s)
        prefix_mask = torch.ones((mask.shape[0], self.prefix_length), device=mask.device)
        mask_cat = torch.cat((prefix_mask, mask), dim=1)

        # 5. Forward pass through GPT-2
        # We must use 'inputs_embeds' because we constructed the embeddings manually
        out = self.gpt(inputs_embeds=embedding_cat, attention_mask=mask_cat)
        
        return out

    def parameters(self, recurse: bool = True):
        # Trick: If we only want to train the mapping network, 
        # we can filter parameters here or in the optimizer.
        return super().parameters(recurse)

    def train_mapping_only(self):
        # Freeze GPT-2, Train only the Mapping Network
        for param in self.gpt.parameters():
            param.requires_grad = False
        
        for param in self.clip_project.parameters():
            param.requires_grad = True

# --- Helper function for Inference ---

def generate_caption(model, tokenizer, clip_embed, max_len=20, temperature=1.0, device='cuda'):
    model.eval()
    with torch.no_grad():
        # 1. Get the prefix from the mapping network
        prefix = model.clip_project(clip_embed).view(1, model.prefix_length, -1)
        
        generated = []
        
        # Start with the prefix
        inputs_embeds = prefix
        
        for _ in range(max_len):
            # Forward pass just to get the next token
            outputs = model.gpt(inputs_embeds=inputs_embeds)
            logits = outputs.logits
            
            # Get next token from the last position
            next_token_logits = logits[:, -1, :] / temperature
            next_token = torch.argmax(next_token_logits, dim=-1).unsqueeze(0)
            
            # Stop if EOS
            if next_token.item() == tokenizer.eos_token_id:
                break
                
            generated.append(next_token.item())
            
            # Prepare input for next step
            # We must embed the newly generated token and append it
            next_token_embed = model.gpt.transformer.wte(next_token)
            inputs_embeds = torch.cat((inputs_embeds, next_token_embed), dim=1)
            
    return tokenizer.decode(generated)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 1. Configuration
    PREFIX_LEN = 10
    CLIP_EMBED_DIM = 512 # e.g. ViT-B/32
    BATCH_SIZE = 4
    
    # 2. Instantiate Model
    # normalize_prefix=True helps training stability
    model = ClipCapModel(prefix_length=PREFIX_LEN, prefix_size=CLIP_EMBED_DIM, normalize_prefix=True)
    model.to(device)
    
    # To replicate the paper's main result, freeze GPT and train mapper:
    model.train_mapping_only()
    
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token # GPT2 doesn't have a pad token by default

    # 3. Simulate Dummy Data
    # Random CLIP embeddings (as if extracted from images)
    dummy_clip_embeds = torch.randn(BATCH_SIZE, CLIP_EMBED_DIM).to(device)
    
    # Dummy Captions
    captions = ["A dog playing in the park.", "A cat sitting on a sofa.", "A car driving fast.", "A bird flying."]
    tokens = tokenizer(captions, return_tensors='pt', padding=True, truncation=True)
    input_ids = tokens['input_ids'].to(device)
    attention_mask = tokens['attention_mask'].to(device)

    # 4. Training Step
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    
    model.train()
    optimizer.zero_grad()
    
    outputs = model(input_ids, attention_mask, dummy_clip_embeds)
    logits = outputs.logits # Shape: (Batch, Prefix_Len + Seq_Len, Vocab)

    # 5. Calculate Loss
    # We only care about predicting the CAPTION tokens, not the prefix.
    # The logits include the prefix positions, so we need to align labels.
    
    # Exclude the prefix logits from the beginning
    logits_caption = logits[:, PREFIX_LEN - 1: -1] 
    
    # Use input_ids as targets
    loss = F.cross_entropy(logits_caption.reshape(-1, logits.shape[-1]), input_ids.flatten(), ignore_index=tokenizer.pad_token_id)
    
    print(f"Training Loss: {loss.item()}")
    loss.backward()
    optimizer.step()

    # 6. Inference Example
    print("--- Inference ---")
    test_clip_embed = torch.randn(1, CLIP_EMBED_DIM).to(device) # Single image embed
    caption = generate_caption(model, tokenizer, test_clip_embed, device=device)
    print("Generated Caption:", caption)

if __name__ == "__main__":
    main()