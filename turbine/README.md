# Jet Turbine Synthesis

This directory contains the research and code for synthesizing a jet turbine scrape using physical modeling techniques.

💿 **[Read about it here](https://lemoinehcl.github.io/turbine/)**

## Project Overview
This project explores the transition from 1D string synthesis (Karplus-Strong) to 2D inharmonic modal synthesis. By analyzing a real recording of a Tumansky R-11 turbojet compressor spool, I extracted:
1.  Inharmonic mode ratios (1.0, 1.97, 3.17, 4.04, 6.24, 8.22).
2.  The rotational frequency of the motor (10.3 Hz / 617 RPM).
3.  The T60 decay time (5.14 seconds).

These parameters were used to tune a bank of parallel two-pole resonant filters to recreate the metallic scrape.

## Directory Contents
*   `index.html`: The frontend web page with the narrative, audio players, and plots.
*   `images/`: FFT spectra, spectrograms, and waveform plots.
*   `audio/`: The raw and synthesized audio files.
*   `code/`: 
    *   `model.ipynb`: The Jupyter Notebook containing the FFT analysis, peak finding, and synthesis algorithms.
    *   `dsp_utils.py`: Python helper functions for audio generation.
    *   `plot_utils.py`: Python helper functions for plotting.

## Running the Code
To run the Jupyter Notebook locally, you will need to install the dependencies:
```bash
pip install numpy scipy matplotlib librosa noisereduce