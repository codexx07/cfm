import torch
import math


class AudioPreprocessor:
    """Simple audio preprocessing utilities using torch.

    Provides:
    - `waveform_to_stft` using `torch.stft`
    - `stft_to_waveform` using `torch.istft`
    - `waveform_to_mel` and `mel_to_waveform` (mel->linear inversion via pseudo-inverse + Griffin-Lim optional)

    These are lightweight helpers intended for small experiments.
    """

    def __init__(self, sample_rate=16000, n_fft=512, hop_length=128, n_mels=80, device='cpu'):
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.device = device

        # Build a mel filter matrix (numpy-free)
        self.mel_fb = self._build_mel_filter()

    def _hz_to_mel(self, hz):
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def _mel_to_hz(self, mel):
        return 700.0 * (10 ** (mel / 2595.0) - 1.0)

    def _build_mel_filter(self):
        # Create mel filterbank matrix: shape [n_mels, n_fft//2 + 1]
        fmax = self.sample_rate / 2.0
        mel_min = self._hz_to_mel(0.0)
        mel_max = self._hz_to_mel(fmax)
        mels = [mel_min + (mel_max - mel_min) * i / (self.n_mels + 1) for i in range(self.n_mels + 2)]
        hz = [self._mel_to_hz(m) for m in mels]

        fft_bins = [i * fmax / (self.n_fft // 2) for i in range(self.n_fft // 2 + 1)]

        fb = torch.zeros(self.n_mels, self.n_fft // 2 + 1, device=self.device)
        for m in range(1, self.n_mels + 1):
            f_m_minus = hz[m - 1]
            f_m = hz[m]
            f_m_plus = hz[m + 1]

            for k, f in enumerate(fft_bins):
                if f_m_minus < f <= f_m:
                    fb[m - 1, k] = (f - f_m_minus) / (f_m - f_m_minus + 1e-8)
                elif f_m < f <= f_m_plus:
                    fb[m - 1, k] = (f_m_plus - f) / (f_m_plus - f_m + 1e-8)
        return fb

    def waveform_to_stft(self, wav):
        """wav: [B, T]
        returns complex STFT: [B, F, TT] as real-valued magnitude and phase tensors
        """
        stft = torch.stft(wav, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.n_fft,
                          center=True, return_complex=True)
        # stft: [B, F, TT] complex
        mag = torch.abs(stft)
        phase = torch.angle(stft)
        return mag, phase

    def stft_to_waveform(self, mag, phase):
        # Reconstruct complex STFT
        comp = torch.polar(mag, phase)
        wav = torch.istft(comp, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.n_fft, center=True)
        return wav

    def waveform_to_mel(self, wav):
        """Compute mel-spectrogram magnitude from waveform.
        wav: [B, T]
        returns mel: [B, n_mels, TT]
        """
        mag, phase = self.waveform_to_stft(wav)
        # mag: [B, F, TT]
        mel = torch.matmul(self.mel_fb, mag)
        return mel

    def mel_to_linear(self, mel):
        """Approximate linear spectrogram from mel by pseudo-inverse of the filterbank."""
        # Solve linear = pinv(mel_fb) @ mel
        fb = self.mel_fb
        pinv = torch.pinverse(fb)
        # mel: [B, n_mels, TT] -> linear: [B, F, TT]
        return torch.matmul(pinv, mel)

    def mel_to_waveform(self, mel, n_iter=32):
        """Invert mel to waveform approximately via Griffin-Lim on the estimated linear spectrogram."""
        linear = self.mel_to_linear(mel)
        # initialize with random phase
        B, F, TT = linear.shape
        phase = torch.rand(B, F, TT, device=linear.device) * 2 * math.pi - math.pi
        for _ in range(n_iter):
            wav = self.stft_to_waveform(linear, phase)
            mag, phase = self.waveform_to_stft(wav)
        return wav
