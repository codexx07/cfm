import torch
from torch.utils.data import Dataset, DataLoader
from .audio_preprocessing import AudioPreprocessor


class LibriSpeechFlowDataset(Dataset):
    def __init__(self, root_dir, split='train', sample_rate=16000, duration=1.0):
        self.root_dir = root_dir
        # In a real scenario, we'd collect file paths here
        self.samples = list(range(1000))
        self.sample_rate = sample_rate
        self.duration = duration
        self.preproc = AudioPreprocessor(sample_rate=sample_rate, device='cpu')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        # Mock raw waveform: [T]
        T = int(self.sample_rate * self.duration)
        clean_wav = torch.randn(T)

        # Create noisy waveform
        noise = 0.5 * torch.randn(T)
        noisy_wav = clean_wav + noise

        # Convert to mel-spectrograms: [n_mels, TT]
        clean_mel = self.preproc.waveform_to_mel(clean_wav.unsqueeze(0)).squeeze(0)
        noisy_mel = self.preproc.waveform_to_mel(noisy_wav.unsqueeze(0)).squeeze(0)
        noise_mel = self.preproc.waveform_to_mel(noise.unsqueeze(0)).squeeze(0)

        # Return both waveform and mel features for flexibility
        return {
            'clean_wav': clean_wav,
            'noisy_wav': noisy_wav,
            'noise_wav': noise,
            'clean_mel': clean_mel,
            'noisy_mel': noisy_mel,
            'noise_mel': noise_mel,
        }


def get_dataloader(batch_size=32):
    dataset = LibriSpeechFlowDataset(root_dir='./data')
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)
