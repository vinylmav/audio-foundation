"""
TRACE THE MEL PIPELINE — One frame, every step, real numbers.
Run this. Read the output top to bottom. Don't skim.
"""
import numpy as np

# ============================================================
# STAGE 1: Make a simple signal
# ============================================================
sr = 8000       # 8000 samples per second
duration = 1.0  # 1 second
N = int(sr * duration)
t = np.arange(N) / sr

# Three tones at exact bin-aligned frequencies (no leakage)
# With frame_size=256, bin spacing = sr/256 = 31.25 Hz
# So pick frequencies that are multiples of 31.25:
#   50*31.25 is not clean. Let's pick: 125 Hz (bin4), 500 Hz (bin16), 1500 Hz (bin48)
f_low = 125     # bin 4
f_mid = 500     # bin 16
f_high = 1500   # bin 48

signal = (
    10.0 * np.sin(2 * np.pi * f_low * t) +    # 125 Hz,  LOUD
     3.0 * np.sin(2 * np.pi * f_mid * t) +     # 500 Hz,  medium
     0.5 * np.sin(2 * np.pi * f_high * t)      # 1500 Hz, quiet
)

print("=" * 60)
print("STAGE 1: Our signal")
print("=" * 60)
print(f"  Sample rate: {sr} Hz")
print("  Three tones:")
print(f"    {f_low} Hz  — amplitude 10 (LOUD)")
print(f"    {f_mid} Hz  — amplitude 3  (medium)")
print(f"    {f_high} Hz — amplitude 0.5 (quiet)")
print()

# ============================================================
# STAGE 2: Take ONE frame and apply FFT
# ============================================================
frame_size = 256
frame = signal[:frame_size]
window = np.hanning(frame_size)
frame_windowed = frame * window

fft_result = np.fft.rfft(frame_windowed)
magnitudes = np.abs(fft_result)

n_bins = len(magnitudes)  # 129 bins
bin_freqs = np.arange(n_bins) * sr / frame_size
bin_spacing = sr / frame_size

print("=" * 60)
print("STAGE 2: FFT of one frame")
print("=" * 60)
print(f"  Frame size: {frame_size} samples")
print(f"  rfft output: {n_bins} bins")
print(f"  Bin spacing: {bin_spacing} Hz")
print()
print("  Showing bins with magnitude > 5.0 (the interesting ones):")
print(f"  {'Bin':>4}  {'Freq (Hz)':>10}  {'Magnitude':>10}")
print(f"  {'---':>4}  {'--------':>10}  {'---------':>10}")
for i in range(n_bins):
    if magnitudes[i] > 5.0:
        print(f"{i:>4}  {bin_freqs[i]:>10.1f}  {magnitudes[i]:>10.2f}")

print()
print("  Three spikes — exactly where our three tones are.")
print(f"  This vector of {n_bins} magnitudes is what ONE STFT frame looks like.")
print()

# ============================================================
# STAGE 3: The problem
# ============================================================
print("=" * 60)
print("STAGE 3: Why not just use these 129 bins?")
print("=" * 60)
print(f"""
  Each bin covers exactly {bin_spacing} Hz. That's LINEAR spacing.
  Bin 0 = 0 Hz, Bin 1 = {bin_spacing} Hz, Bin 2 = {2*bin_spacing} Hz, etc.

  Your ear doesn't care equally about all bins.
  The jump from {f_low} Hz to {2*f_low} Hz sounds HUGE (one octave).
  The jump from 3000 Hz to 3{int(bin_spacing)} Hz sounds like... nothing.

  We want fewer numbers that match your ear's grouping.
  The mel filterbank compresses {n_bins} bins → a handful of bands.
  Let's build one with just 6 filters to see every number.
""")

# ============================================================
# STAGE 4: Create 6 mel filters
# ============================================================
n_filters = 6
n_points = n_filters + 2  # 8 points for 6 triangles

f_min = 0
f_max = sr / 2  # 4000 Hz

mel_min = 2595 * np.log10(1 + f_min / 700)
mel_max = 2595 * np.log10(1 + f_max / 700)

mel_points = np.linspace(mel_min, mel_max, n_points)
hz_points = 700 * (10 ** (mel_points / 2595) - 1)
bin_points = hz_points * frame_size / sr

print("=" * 60)
print("STAGE 4: Setting up 6 mel filters")
print("=" * 60)
print(f"\n  We need {n_points} boundary points for {n_filters} filters.")
print("  (Each triangle needs 3 points; neighbors share edges.)")
print()
print(f"  Step A: Space {n_points} points equally in MEL (perceptual scale):")
print(f"    Mel: {', '.join(f'{m:.0f}' for m in mel_points)}")
print()
print("  Step B: Convert back to Hz:")
print(f"    Hz:  {', '.join(f'{h:.0f}' for h in hz_points)}")
print()
print("    Look at the Hz gaps!")
gap_strs = []
for i in range(len(hz_points) - 1):
    gap_strs.append(f"{hz_points[i+1] - hz_points[i]:.0f}")
print(f"    Gaps: {', '.join(gap_strs)} Hz")
print("    Small gaps at low frequencies, big gaps at high frequencies.")
print("    That's the mel scale in action.")
print()
print("  Step C: Convert Hz to bin indices:")
print(f"    Bins: {', '.join(f'{b:.1f}' for b in bin_points)}")
print()
print(f"  These {n_points} boundary points define {n_filters} triangles:")
for i in range(n_filters):
    left_hz = hz_points[i]
    peak_hz = hz_points[i + 1]
    right_hz = hz_points[i + 2]
    print(f"Filter {i}: {left_hz:>6.0f} Hz → {peak_hz:>6.0f} Hz → {right_hz:>6.0f} Hz")
print()

# ============================================================
# STAGE 5: Build filters and show weights
# ============================================================
filterbank = np.zeros((n_filters, n_bins))

for i in range(n_filters):
    left = bin_points[i]
    peak = bin_points[i + 1]
    right = bin_points[i + 2]
    for j in range(n_bins):
        if left <= j < peak and peak != left:
            filterbank[i][j] = (j - left) / (peak - left)
        elif peak <= j <= right and right != peak:
            filterbank[i][j] = (right - j) / (right - peak)

print("=" * 60)
print("STAGE 5: Filter weights (only showing nonzero weights)")
print("=" * 60)
print()
for f in range(n_filters):
    left_hz = hz_points[f]
    peak_hz = hz_points[f + 1]
    right_hz = hz_points[f + 2]
    active = [(j, filterbank[f][j]) for j in range(n_bins) if filterbank[f][j] > 0.001]
    print(f"  FILTER {f} ({left_hz:.0f}–{right_hz:.0f} Hz): {len(active)} bins active")
    for bin_idx, weight in active:
        bar = "█" * int(weight * 20)
        print(f"    bin {bin_idx:>3} ({bin_freqs[bin_idx]:>6.1f} Hz): "
              f"weight={weight:.3f} {bar}")
    print()

# ============================================================
# STAGE 6: Apply each filter — THE KEY STEP
# ============================================================
print("=" * 60)
print("STAGE 6: Applying filters — THIS IS THE CORE")
print("=" * 60)
print()
print("  For each filter: multiply every bin's magnitude by that")
print("  filter's weight, then ADD them up. Result = one number.")
print()

mel_output = []

for f in range(n_filters):
    left_hz = hz_points[f]
    right_hz = hz_points[f + 2]
    total = 0.0
    print(f"  --- FILTER {f} ({left_hz:.0f}–{right_hz:.0f} Hz) ---")
    for j in range(n_bins):
        w = filterbank[f][j]
        if w > 0.001:
            product = magnitudes[j] * w
            total += product
            note = ""
            if magnitudes[j] > 5.0:
                note = " ← BIG magnitude here!"
            print(f"bin {j:>3} ({bin_freqs[j]:>6.1f} Hz): "
                  f"{magnitudes[j]:>7.2f} × {w:.3f} = {product:>8.3f}{note}")
    print(f"    {'':>36}----------")
    print(f"    {'':>36}SUM = {total:.3f}")
    mel_output.append(total)
    print()

# ============================================================
# STAGE 7: The result
# ============================================================
print("=" * 60)
print("STAGE 7: Before and After")
print("=" * 60)
print()
print(f"  BEFORE (FFT): {n_bins} numbers — one per frequency bin")
print(f"  AFTER  (Mel):  {n_filters} numbers — one per perceptual band")
print()
for f in range(n_filters):
    left_hz = hz_points[f]
    right_hz = hz_points[f + 2]
    bar = "█" * int(mel_output[f] / 10)
    print(f"Band {f} ({left_hz:>5.0f}–{right_hz:>5.0f} Hz):{mel_output[f]:>8.2f} {bar}")

print(f"""
  Band 0 is big → the loud 125 Hz tone lives there.
  Band 2 is medium → the 500 Hz tone lives there.
  Band 4/5 catches the quiet 1500 Hz tone.

  {n_bins} bins compressed to {n_filters} bands. That's the mel filterbank.
""")

# ============================================================
# STAGE 8: Verify matrix multiply = same thing
# ============================================================
print("=" * 60)
print("STAGE 8: Matrix multiply does the same thing")
print("=" * 60)
manual = np.array(mel_output)
matrix = magnitudes @ filterbank.T
print(f"{matrix.shape}")
print(f"{magnitudes.shape}")
print(f"\n  Manual loop:     {np.array2string(manual, precision=2)}")
print(f"  Matrix multiply: {np.array2string(matrix, precision=2)}")
print(f"  Match: {np.allclose(manual, matrix)}")
print()
print("  Your code: mel_power = spectrogram_power @ matrix.T")
print("  Same operation, applied to ALL frames at once.")
