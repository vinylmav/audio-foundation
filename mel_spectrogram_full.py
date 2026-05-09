import librosa
import numpy as np

audio, sr = librosa.load("practice-sessions/may-8/HeavyIsTheCROWN.flac")

frame_size = 2048
overlap = 1024
n_mels = 40

def fft_each_frame(frame):
    """
        Returns the set of bins filled with complex-numbers for the given frame
    """
    window = np.hanning(len(frame))
    frame_windowed = frame * window
    result = np.fft.rfft(frame_windowed)
    abs_result = np.abs(result)
    return abs_result

def stft(audio_file, sr=sr, frame_size=frame_size, overlap_size=overlap):
    """
        Processes the audio file in chunks, frame by frame and return a STFT matrix.
    """
    stft_matrix = []
    for i in range(0, len(audio_file) - frame_size, overlap_size):
        start = i
        end = i + frame_size
        frame = audio_file[start:end]
        frame_fft = fft_each_frame(frame)
        stft_matrix.append(frame_fft)
    return stft_matrix

def construct_mel_filterbank(n_filters=n_mels, sr=sr, frame_size=frame_size):
    """
        Constructs mel filterbank with given no of bands, frame size and sample rate.
    """
    min_freq = 0
    max_freq = sr//2
    min_mel = 2595 * np.log10(1 + min_freq/700)
    max_mel = 2595 * np.log10(1 + max_freq/700)
    # n filters need n+2 points
    eq_spaced_mel_points = np.linspace(min_mel, max_mel, n_filters + 2)
    mel_freqs = 700 * (10 ** (eq_spaced_mel_points / 2595) - 1)
    mel_bins = mel_freqs * frame_size / sr
    mel_filter_bank = np.zeros((n_filters, frame_size//2 + 1))
    for i in range(n_filters):
        left = mel_bins[i]
        peak = mel_bins[i+1]
        right = mel_bins[i+2]
        for j in range(frame_size//2 + 1):
            if left <= j < peak and left != peak:
                mel_filter_bank[i][j] = (j - left) / (peak - left)
            elif peak <= j <= right and right != peak:
                mel_filter_bank[i][j] = (right - j) / (right - peak)
        mel_filter_bank[i] /= (right - left)
    return mel_filter_bank

def make_mel_spectrogram(filterbank, stft_matrix):
    """
        Construct the actual mel spectrogram with given mel filters and stft result.
    """
    stft_matrix = np.array(stft_matrix)
    mel_spctrogram = stft_matrix @ filterbank.T
    return mel_spctrogram

def visualise_mel_spectrogram(mel_spectrogram, sr=sr, overlap_size=overlap):
    import matplotlib.pyplot as plt
    log_mel = 20 * np.log10(mel_spectrogram.T + 1e-9)  # (n_filters, n_frames)
    n_frames = log_mel.shape[1]
    time_axis = np.linspace(0, n_frames * overlap_size / sr, n_frames)
    plt.figure(figsize=(12, 6))
    plt.imshow(log_mel, aspect='auto', origin='lower',
               extent=(time_axis[0], time_axis[-1], 0, mel_spectrogram.shape[0]))
    plt.colorbar(label='dB')
    plt.xlabel('time (s)')
    # plt.xlim((0, 10))
    plt.ylabel('mel filter index')
    plt.title('my mel spectrogram')
    plt.show()

# understand that no of bins is not equal to the frame size.
# it is actually frame size/2 + 1

stft_matrix = stft(audio_file=audio, sr=sr)
mel_filters = construct_mel_filterbank(sr=sr)
# mel = make_mel_spectrogram(mel_filters, stft_matrix)
# visualise_mel_spectrogram(mel_spectrogram=mel.T)
mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_fft=frame_size,
    hop_length=overlap, win_length=frame_size//2, n_mels=40)
visualise_mel_spectrogram(mel_spectrogram=mel)
print(f'shape {mel.T.shape}')
