import torch
import copy
from transformers import LlavaForConditionalGeneration, LlavaConfig

# --- 1. Configuration ---
model_id = "llava-hf/llava-1.5-7b-hf" # Example ID
ema_decay = 0.999  # Common values are 0.99, 0.999, 0.9999
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 2. Initialize Models ---
# Load the configuration (assuming you have your config object ready)
# config = ... 

# Initialize Student (The model you provided)
student_model = LlavaForConditionalGeneration.from_pretrained(
    model_id,
    # config=config # Uncomment if you have a custom config
)
student_model.to(device)
student_model.train()

# Initialize Teacher (A deep copy of the student)
teacher_model = copy.deepcopy(student_model)
teacher_model.to(device)
teacher_model.eval() # Teacher is usually in eval mode

# Turn off gradients for the Teacher to save memory and computation
for param in teacher_model.parameters():
    param.requires_grad = False

# --- 3. The EMA Updater Utility ---
class EMA:
    def __init__(self, model, decay):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}

    def register(self):
        """Register the current parameters of the model (usually the teacher init)."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self, student_model):
        """Update the internal shadow weights (Teacher) using Student weights."""
        for name, param in student_model.named_parameters():
            if param.requires_grad:
                # Retrieve the teacher's current weight (shadow)
                new_average = (1.0 - self.decay) * param.data + self.decay * self.teacher_params[name]
                self.teacher_params[name] = new_average.clone()

# A simpler, direct way to update without a wrapper class if models are identical architecture:
def update_ema_weights(student, teacher, alpha):
    """
    Updates teacher weights: teacher = alpha * teacher + (1 - alpha) * student
    """
    with torch.no_grad():
        student_params = dict(student.named_parameters())
        teacher_params = dict(teacher.named_parameters())
        
        for key in student_params:
            if key in teacher_params:
                # Update teacher weight
                teacher_params[key].data.mul_(alpha).add_(
                    student_params[key].data, alpha=(1 - alpha)
                )

# --- 4. Optimizer ---
optimizer = torch.optim.AdamW(student_model.parameters(), lr=2e-5)

# --- 5. Mock Training Loop ---
# Assuming you have a dataloader
# for batch in dataloader:
    
    # --- A. Student Step ---
    # optimizer.zero_grad()
    
    # Forward pass (inputs depend on your data processing)
    # outputs = student_model(input_ids=..., pixel_values=..., labels=...)
    # loss = outputs.loss
    
    # loss.backward()
    # optimizer.step()
    
    # --- B. Teacher EMA Update ---
    # Update teacher weights immediately after student update
    update_ema_weights(student_model, teacher_model, ema_decay)

    # Note: If you want to log validation metrics, usually you use the Teacher model
    # as it tends to generalize better.