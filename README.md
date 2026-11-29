# Silikon
 Silikon 🔬

A tiny 100K parameter GRU language model trained on embedded systems knowledge, designed to run on Raspberry Pi Pico (RP2040).

## What is Silikon?

Silikon is a language model built from scratch and trained entirely on embedded systems Wikipedia data. Built on Android (Termux) + Google Colab T4 GPU.

No cloud at runtime. No internet. Pure embedded AI.

## Model

- 100,300 parameters
- GRU architecture
- 500 word vocabulary
- Trained on 180K word embedded systems corpusl
- Loss: 2.94

## Architecture
Embedding  (500 x 24)  = 12,000
GRU        (24 -> 100) = 62,100
Output     (100 -> 500) = 50,100
Biases                  =   100
Total                   = 100,300
## Dataset

180K words scraped from Wikipedia:
- Microcontrollers: AVR, ARM, RP2040, ESP32, STM32
- Protocols: UART, SPI, I2C, GPIO, JTAG
- Concepts: Interrupts, DMA, PWM, ADC, Bootloader
- Tools: Oscilloscope, Firmware, FreeRTOS

Source: Wikipedia (CC BY-SA 3.0)

## Example Output
You: what is uart
Silikon: what is uart a high channel signal input level storage uses cache timer functionality
You: microcontroller
Silikon: microcontroller cortex regulator state machine reset crystals logic input level modes
You: interrupt handler
Silikon: interrupt handler frequency specified high operations mhz clock source crystal voltage
## Usage

### Run on PC/Termux
```bash
pip install numpy wikipedia-api
python data/scraper.py
python inference/generate.py
## Train on Colab
Upload data/embedded.txt
Run training/train_colab.py
Download silikonmodel.npz
Hardware
Built entirely on:
Android phone (Termux)
Google Colab T4 GPU
Raspberry Pi Pico (deployment target)
Author
Ram — ECE student, embedded systems hobbyist
