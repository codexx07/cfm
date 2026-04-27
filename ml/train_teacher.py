import torch
import torch.optim as optim
from models.flow_matching import ConditionalFlowNetwork, FlowMatcher
from data.loader import get_dataloader

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on {device}")

    model = ConditionalFlowNetwork().to(device)
    matcher = FlowMatcher(model)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4)
    dataloader = get_dataloader(batch_size=64)

    epochs = 100
    for epoch in range(epochs):
        total_loss = 0
        for clean, noisy, noise in dataloader:
            clean, noisy, noise = clean.to(device), noisy.to(device), noise.to(device)
            
            optimizer.zero_grad()
            loss = matcher.loss(clean, noise, noisy)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(dataloader):.6f}")
        
        if (epoch + 1) % 10 == 0:
            torch.save(model.state_state_dict(), f"checkpoints/teacher_epoch_{epoch+1}.pt")

if __name__ == "__main__":
    train()
