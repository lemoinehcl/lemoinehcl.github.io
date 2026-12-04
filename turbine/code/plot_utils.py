import matplotlib.pyplot as plt
from scipy.signal import find_peaks
import dsp_utils

def plot_wav_file(wav_file, label, cut=0.0, save_fig=False, fname='../images/temp.png'):
    times, signal, fs = dsp_utils.parse_wav_file(wav_file=wav_file)

    fig = plt.figure(figsize=(12, 8))
    ax1 = plt.subplot2grid((2, 3), (0, 0), colspan=3)
    ax2 = plt.subplot2grid((2, 3), (1, 0), colspan=2)
    ax3 = plt.subplot2grid((2, 3), (1, 2), rowspan=1)

    ax = [ax1, ax2, ax3]
    for a in ax:
        a.grid(alpha=0.5)


    ax[0].plot(times, signal, color = 'black')
    ax[1].plot(times, signal, color = 'black')
    fft_x, fft_y = dsp_utils.get_fft(signal, fs=fs)
    ax[2].plot(fft_x, fft_y, color = 'black')

    ax[0].set_xlim(0, max(times))
    ax[1].set_xlim(cut, cut+0.1)
    ax[2].set_xlim(0, 1000)

    for i in range(2):
        ax[i].set_xlabel('Time [s]')
        ax[i].set_ylabel('Amplitude')

    fig.suptitle(label, fontsize=18)
    ax[0].set_title('Time Domain')
    ax[1].set_title('Time Domain [subset]')
    ax[2].set_title('Freq Domain')

    ax[2].set_xlabel('Frequency [Hz]')
    ax[2].set_ylabel('Magnitude')

    ax[2].yaxis.tick_right()
    ax[2].yaxis.set_label_position("right")

    fig.tight_layout()
    if save_fig:
        plt.savefig(fname)

    plt.show()

def plot_turb_file(wav_file, label, save_fig=False, fname='../images/temp.png'):
    times, signal, fs = dsp_utils.parse_wav_file(wav_file=wav_file)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={'width_ratios':[3, 1]})
    ax[0].plot(times, signal, color='black')
    fft_x, fft_y = dsp_utils.get_fft(signal, fs)
    ax[1].plot(fft_x, fft_y, color='black')

    ax[0].set_title('Time Domain')
    ax[0].set_xlabel('Time [s]')
    ax[0].set_ylabel('Amplitude')

    ax[1].set_title('Freq Domain')
    ax[1].set_xlabel('Frequency [Hz]')
    ax[1].set_ylabel('Magnitude')
    ax[1].yaxis.tick_right()
    ax[1].yaxis.set_label_position("right")

    ax[0].set_xlim(0, max(times))
    ax[1].set_xlim(0, 10000)

    for a in ax:
        a.grid(alpha=0.5)

    fig.suptitle(label, fontsize=18)
    fig.tight_layout()
    if save_fig:
        plt.savefig(fname)
    plt.show()

def get_peaks(wav_file, title='Peaks', save_fig=False, fname='../images/temp.png'):
    _, clean_signal, fs = dsp_utils.parse_wav_file(wav_file=wav_file)
    clean_fft_x, clean_fft_y = dsp_utils.get_fft(clean_signal, fs)
    
    df = clean_fft_x[1] - clean_fft_x[0]
    min_dist = int(220/df)

    valid_mask = clean_fft_x >= 320
    x_valid = clean_fft_x[valid_mask]
    y_valid = clean_fft_y[valid_mask]

    peaks, _ = find_peaks(y_valid,
                                   height=0.002,
                                   prominence=0.0025,
                                   distance=min_dist)

    fig, ax = plt.subplots(1, figsize=(9, 6))
    ax.plot(clean_fft_x, clean_fft_y, color='black')

    motor = x_valid[peaks[0]]
    freqs = [x_valid[x] for x in peaks[1:7] if x_valid[x] <= 10000]

    for i, freq in enumerate(freqs):
        ax.axvline(freq, color=f'C{i}', ls='--', label=f'Partial {i+1}\n Freq: {freq:.1f} Hz')

    ax.axvline(motor, color='C6', ls='dotted', label=f'Motor Noise\n Freq: {motor:.0f} Hz')

    ax.set_xlabel('Frequency [Hz]')
    ax.set_ylabel('Magnitude')
    ax.legend(loc='center left', bbox_to_anchor=(1.0, 0.5), frameon=True, edgecolor="black", fancybox=False)

    ax.set_xlim(0, 10000)
    ax.grid(alpha=0.5)

    ax.set_title(title, fontsize=18)
    fig.tight_layout()
    if save_fig:
        plt.savefig(fname)
    plt.show()

    return motor, freqs