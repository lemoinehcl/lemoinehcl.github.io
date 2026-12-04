# Analog Waveform Generator

This directory contains the documentation and media for an analog electronics project built for an Electronics course.

🌐 **[Read about it here](https://lemoinehcl.github.io/electronics/)**

## Project Overview
The goal of this project was to recreate digital DSP waveform generation using purely analog circuits. The circuit was built on a breadboard using:
*   A 555 timer in an astable configuration to generate square and triangle waves.
*   Op-amps for summing and wavefolding/clipping.

While the oscillator, mixer, and basic waves functioned as expected, the analog wavefolder failed in the physical circuit due to diode voltage drops and op-amp asymmetry.

## Directory Contents
*   `index.html`: The web page documenting the circuit design, LTSpice simulations, and oscilloscope traces.
*   `electronics_project.pdf`: The full, original lab report (LaTeX format).
*   `images/`: LTSpice schematics, oscilloscope traces, and plots comparing real vs. ideal waveforms.

## Note
This project contains no executable code. It serves as an exploration of hardware limitations and the physical realities of analog signal processing.