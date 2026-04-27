import torch
import torch.nn as nn
import torch.optim as optim
from models.flow_matching import ConditionalFlowNetwork, StudentConditionalFlowNetwork
from data.loader import get_dataloader

def distill():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load Teacher
    teacher = ConditionalFlowNetwork(hidden_dim=512).to(device)
    teacher.load_state_dict(torch.load("checkpoints/teacher_final.pt"))
    teacher.eval()

    # Initialize Student (Smaller)
    student = StudentConditionalFlowNetwork(hidden_dim=128, num_layers=3, dropout=0.05).to(device)
    optimizer = optim.AdamW(student.parameters(), lr=2e-4)
    dataloader = get_dataloader(batch_size=64)

    print("Starting Distillation (Trajectory Matching)...")
    
    for epoch in range(50):
        for batch in dataloader:
            # dataloader yields dict with waveforms and mel specs
            clean_mel = batch['clean_mel'].to(device)   # [B, F, T]
            noisy_mel = batch['noisy_mel'].to(device)
            noise_mel = batch['noise_mel'].to(device)

            B = clean_mel.shape[0]
            t = torch.rand(B, 1, device=device)

            # Mix along time frames: expand t to match [B,1,1]
            t_exp = t.unsqueeze(-1)
            xt = (1 - t_exp) * clean_mel + t_exp * noise_mel

            with torch.no_grad():
                v_teacher = teacher(xt, t, noisy_mel)

            v_student = student(xt, t, noisy_mel)

            # Distillation Loss: Match teacher velocity
            loss = torch.mean((v_student - v_teacher) ** 2)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
        print(f"Distillation Epoch {epoch+1}, Loss: {loss.item():.6f}")

        # Save intermediate student checkpoint
        torch.save(student.state_dict(), f"checkpoints/student_epoch_{epoch+1}.pt")

    # Final save
    torch.save(student.state_dict(), "checkpoints/student_final.pt")

if __name__ == "__main__":
    distill()
