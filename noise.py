import numpy as np
import wave
import struct
import sys
import os

def add_static_noise(input_file, output_file, noise_level=0.05):
    """
    Add synthetic static noise to a WAV audio file.
    
    Args:
        input_file: Path to input WAV file
        output_file: Path to output WAV file
        noise_level: Noise amplitude as a fraction of max amplitude (0.0 to 1.0)
    """
    with wave.open(input_file, 'rb') as wav_in:
        n_channels = wav_in.getnchannels()
        sampwidth = wav_in.getsampwidth()
        framerate = wav_in.getframerate()
        n_frames = wav_in.getnframes()
        frames = wav_in.readframes(n_frames)

    # Determine dtype based on sample width
    if sampwidth == 1:
        dtype = np.uint8
        max_val = 255
    elif sampwidth == 2:
        dtype = np.int16
        max_val = 32767
    elif sampwidth == 4:
        dtype = np.int32
        max_val = 2147483647
    else:
        raise ValueError(f"Unsupported sample width: {sampwidth}")

    # Convert bytes to numpy array
    samples = np.frombuffer(frames, dtype=dtype).astype(np.float64)

    # Generate white noise (static)
    noise = np.random.uniform(-1, 1, size=samples.shape)
    noise_amplitude = noise_level * max_val

    # Add noise and clip to valid range
    noisy_samples = samples + noise * noise_amplitude
    if dtype == np.uint8:
        noisy_samples = np.clip(noisy_samples, 0, max_val)
    else:
        noisy_samples = np.clip(noisy_samples, -max_val, max_val)

    noisy_samples = noisy_samples.astype(dtype)

    # Write output
    with wave.open(output_file, 'wb') as wav_out:
        wav_out.setnchannels(n_channels)
        wav_out.setsampwidth(sampwidth)
        wav_out.setframerate(framerate)
        wav_out.writeframes(noisy_samples.tobytes())

    print(f"Done! Noisy audio saved to: {output_file}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python add_noise.py <input.wav> <output.wav> [noise_level]")
        print("  noise_level: float between 0.0 and 1.0 (default: 0.05)")
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2]
    level = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05

    add_static_noise(input_path, output_path, noise_level=level)