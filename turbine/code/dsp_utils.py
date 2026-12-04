import wave
import numpy as np
from scipy.fft import fft, fftfreq
import librosa
from scipy.io import wavfile
from scipy.signal import lfilter
import noisereduce as nr
import soundfile as sf
import os

def norm(x, a = 2):
    n = a/max(x)
    wav = [i*n for i in x]
    return wav

def get_fft(signal, fs=44100):
    n_samples = len(signal)
    tot_fft = fft(signal)
    freqs= fftfreq(n_samples, 1 / fs)
    half_samples = n_samples // 2
    fft_x = freqs[:half_samples]
    fft_y = np.abs(tot_fft[:half_samples]) * 2 / n_samples
    return fft_x, fft_y

to_16 = lambda wav, amp: np.int16(wav * amp * (2**15 - 1))
def wave_to_file(wav, fname="temp.wav", amp=0.5, fs = 44100):
    wav = np.array(wav)
    wav = to_16(wav, amp)
    wavfile.write(os.path.join("../audio", fname), fs, wav)

def parse_wav_file(wav_file):
    wav = wave.open(wav_file, 'rb')
    sample_freq = wav.getframerate()
    n_samples = wav.getnframes()
    t_audio = n_samples/sample_freq
    n_channels = wav.getnchannels()

    signal_wave = wav.readframes(n_samples)
    signal_array = np.frombuffer(signal_wave, dtype=np.int16)

    if n_channels > 1:
        l_channel = signal_array[0::2]
        r_channel = signal_array[1::2]
        signal = norm(r_channel, 1)
    else:
        signal = norm(signal_array, 1)

    times = np.linspace(0, t_audio, num=n_samples)
    return times, signal, sample_freq

def create_wavetable(fs, freq):
    wavetable_size = fs // int(freq)
    wavetable = (2 * np.random.randint(0, 2, wavetable_size) - 1).astype(float)
    return wavetable

def karplus_strong(wavetable, n_samples):
    samples = np.zeros(n_samples)
    
    buffer = wavetable.copy() 
    buffer_size = len(buffer)
    current_sample = 0
    previous_value = 0.0
    
    for i in range(n_samples):
        filtered = 0.5 * (buffer[current_sample] + previous_value)
        
        samples[i] = filtered
        buffer[current_sample] = filtered
        previous_value = filtered
        
        current_sample += 1
        if current_sample >= buffer_size:
            current_sample = 0

    return samples

def guitar(fs, freq, note_len = 4, fname='../audio/tst.wav', save_wave=True):
    wavetable = create_wavetable(fs, freq)
    ks = karplus_strong(wavetable, int(note_len * fs))
    if save_wave:
        wave_to_file(ks, fname, fs=fs)
    return ks

def guitar_seq(notes = ['C2', 'C3', 'C4'],
               fs = 44100,
               note_len = 1.0,
               save_wav = True,
               fname = '../audio/tst.wav'):
    signal = np.zeros(int(fs*note_len*len(notes)))

    idx = 0
    for note in notes:
        freq = librosa.note_to_hz(note)
        wavetable = create_wavetable(fs, freq)
        ks = karplus_strong(wavetable, int(note_len * fs))
        signal[idx:idx+len(ks)] = ks
        idx += len(ks)

    if save_wav:
        wave_to_file(signal, fname, fs=fs)
    return signal

def karplus_strong_drum(wavetable, n_samples, prob):
    samples = np.zeros(n_samples)
    
    buffer = wavetable.copy()
    buffer_size = len(buffer)
    
    current_sample = 0
    previous_value = 0.0
    
    for i in range(n_samples):
        sign = 1.0 if np.random.rand() < prob else -1.0
        
        filtered = sign * 0.5 * (buffer[current_sample] + previous_value)
        samples[i] = filtered
        
        buffer[current_sample] = filtered
        previous_value = filtered
        
        current_sample += 1
        if current_sample >= buffer_size:
            current_sample = 0
            
    return samples


def drum(fs, freq, prob=0.5, note_len=1.0, fname='../audio/tst.wav', save_wave=True):
    wavetable = create_wavetable(fs, freq)
    ks = karplus_strong_drum(wavetable, int(note_len * fs), prob)

    if save_wave:
        wave_to_file(ks, fname, fs=fs)
    return ks    

def drum_seq(probs = [0.0, 0.25, 0.5, 0.75],
               fs = 44100,
               note_len = 1.0,
               save_wav = True,
               fname = '../audio/drum_tst.wav'):
    signal = np.zeros(int(fs*note_len*len(probs)))

    idx = 0
    for prob in probs:
        wavetable = create_wavetable(fs, 120)
        ks = karplus_strong_drum(wavetable, int(note_len * fs), prob)
        signal[idx:idx+len(ks)] = ks
        idx += len(ks)

    if save_wav:
        wave_to_file(signal, fname, fs=fs)
    return signal

def metal_scrape(n_samples, fs=44100, base_freq=120.0):
    noise = np.random.randn(n_samples)

    mode_ratios = [1.0, 2.76, 5.40, 8.93, 13.34, 18.64]
    output = np.zeros(n_samples)
    
    for ratio in mode_ratios:
        freq = base_freq * ratio
        if freq > fs / 2: 
            continue
            
        w0 = 2 * np.pi * freq / fs
        r = 0.998
        theta = w0
        
        b = [1 - r]
        a = [1, -2 * r * np.cos(theta), r**2]
        
        mode_signal = lfilter(b, a, noise)
        output += mode_signal
        
    t = np.arange(n_samples) / fs

    scrape_speed = fs/n_samples
    scrape_env = np.abs(np.sin(np.pi * scrape_speed * t)) 

    chatter = np.random.rand(n_samples) > 0.1 
    scrape_env = scrape_env * chatter

    smooth_filter = np.ones(100) / 100
    scrape_env = np.convolve(scrape_env, smooth_filter, mode='same')
    
    output = output * scrape_env
    
    grit = noise * 0.1 * scrape_env
    output += grit
    
    output = output / np.max(np.abs(output))
    return output

def clean_signal_wav(signal_wav, noise_wav, fname='../audio/temp.wav'):
    signal, rate = sf.read(signal_wav)
    noise, noise_rate = sf.read(noise_wav)

    if rate != noise_rate:
        raise ValueError(f'Sample rate of signal and noise must be the same, got {rate}, {noise_rate}')

    reduced_noise = nr.reduce_noise(y=signal.T,
                                    sr=rate,
                                    y_noise=noise.T,
                                    stationary=True,
                                    prop_decrease=0.9)

    sf.write(fname, reduced_noise.T, rate)

def synth_turbine(note_len, fs=44100, base_freq=995.62, bpf=462.78, t60=5.14):
    n_samples = int(note_len*fs)
    noise = np.random.randn(n_samples)

    mode_ratios = [1.0, 1.97, 3.17, 4.04, 6.24, 8.22]
    output = np.zeros(n_samples)
    
    for ratio in mode_ratios:
        freq = base_freq * ratio
        
        if freq > fs * 0.45: 
            continue
            
        w0 = 2 * np.pi * freq / fs
        r = 10 ** (-3.0 / (t60 * freq))
        
        theta = w0
        
        b = [1 - r]
        a = [1, -2 * r * np.cos(theta), r**2]
        
        mode_signal = lfilter(b, a, noise)
        output += mode_signal
        
    t = np.arange(n_samples) / fs
    scrape_speed = fs/n_samples
    
    scrape_env = np.abs(np.sin(np.pi * scrape_speed * t)) 
    chatter = np.random.rand(n_samples) > 0.1 
    scrape_env = scrape_env * chatter
    
    smooth_filter = np.ones(100) / 100
    scrape_env = np.convolve(scrape_env, smooth_filter, mode='same')
    
    output = output * scrape_env
    
    grit = noise * 0.03 * scrape_env
    
    bpf_tone = np.sin(2 * np.pi * bpf * t) * 0.02 * scrape_env
    
    output = output + grit + bpf_tone
    
    output = output / np.max(np.abs(output))
    return output

turb_vals = [{'Stage': 1, 'Pitch': np.float64(99.83874813114068), 'BPF': np.float64(257.09929092562595), '# Blades': 25}, 
             {'Stage': 2, 'Pitch': np.float64(173.4801387981184), 'BPF': np.float64(298.2351774737261), '# Blades': 29}, 
             {'Stage': 3, 'Pitch': np.float64(285.9287224584147), 'BPF': np.float64(339.37106402182627), '# Blades': 33}, 
             {'Stage': 4, 'Pitch': np.float64(446.2995794009195), 'BPF': np.float64(380.5069505699264), '# Blades': 37}, 
             {'Stage': 5, 'Pitch': np.float64(676.55907526711), 'BPF': np.float64(421.6428371180266), '# Blades': 41}, 
             {'Stage': 6, 'Pitch': np.float64(995.6218650196857), 'BPF': np.float64(462.7787236661267), '# Blades': 45}, 
             {'Stage': 7, 'Pitch': np.float64(1418.419137650111), 'BPF': np.float64(503.91461021422685), '# Blades': 49}, 
             {'Stage': 8, 'Pitch': np.float64(1947.548913197043), 'BPF': np.float64(545.050496762327), '# Blades': 53}, 
             {'Stage': 9, 'Pitch': np.float64(2680.7941543642646), 'BPF': np.float64(586.1863833104272), '# Blades': 57}, 
             {'Stage': 10, 'Pitch': np.float64(3714.9998179597446), 'BPF': np.float64(627.3222698585273), '# Blades': 61}]

def turbine(note_len, stage_n=6, fs=44100):
    if not isinstance(stage_n, int) or stage_n > 10:
        raise ValueError('Stage must be an integer between 1 and 10!')
    
    stage = next((d for d in turb_vals if d["Stage"] == stage_n), None)
    base_freq = stage['Pitch']
    bpf = stage['BPF']

    signal = synth_turbine(note_len, fs=fs, base_freq=base_freq, bpf=bpf, t60=5.14)
    return signal

def turbine_seq(note_lens=[4.0, 4.0, 4.0, 4.0], 
                stages=[6, 5, 6, 7], 
                fs=44100,
                overlap=0.75,
                save_wave=True,
                fname='../audio/synth_turbine_seq.wav'):
    
    if not len(note_lens) == len(stages):
        raise ValueError('note_lens and stages must be same length')
    
    tot_signal = np.array([])

    idx = 0
    for note_len, stage in zip(note_lens, stages):
        signal = turbine(note_len=note_len, stage_n=stage)
        
        end_idx = idx + len(signal)
        if end_idx > len(tot_signal):
            padding = np.zeros(end_idx - len(tot_signal))
            tot_signal = np.concatenate((tot_signal, padding))
            
        tot_signal[idx:end_idx] += signal
        
        idx += int(len(signal) * overlap)

    if save_wave:
        wave_to_file(tot_signal, fname=fname, fs=fs)
        
    return tot_signal
