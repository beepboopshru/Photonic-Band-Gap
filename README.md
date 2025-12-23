# Photonic Band Gap Analyzer

A Python-based graphical user interface (GUI) for calculating and visualizing the band structures of 2D photonic crystals. This tool uses the Plane Wave Expansion (PWE) method to solve Maxwell's equations for periodic dielectric structures.

## Features

- **Interactive GUI**: Built with `tkinter` for easy parameter adjustment and visualization.
- **Lattice Support**: Analyze both **Square** and **Triangular** lattice geometries.
- **Band Structure Calculation**: Computes Transverse Electric (TE) and Transverse Magnetic (TM) modes.
- **Gap Detection**: Automatically identifies and highlights:
  - TE Band Gaps
  - TM Band Gaps
  - Complete Band Gaps (overlapping TE/TM gaps)
- **Customizable Parameters**:
  - Dielectric Constant ($\varepsilon_r$)
  - Radius Ratio ($r/a$)
  - Number of Plane Waves ($NG$) for accuracy control

## Prerequisites

Ensure you have Python 3.x installed along with the following libraries:

*   **NumPy**: For numerical matrix operations.
*   **Matplotlib**: For plotting the band structures.
*   **Tkinter**: Standard Python GUI library (usually included with Python).

## Installation

1.  Clone this repository or download the source code.
2.  Install the required dependencies:

    ```bash
    pip install numpy matplotlib
    ```

## Usage

1.  Navigate to the project directory.
2.  Run the main application file:

    ```bash
    python pbg_gui.py
    ```

3.  **In the Application**:
    *   Select the **Lattice Type** (Square or Triangular).
    *   Input the **Dielectric Constant** (e.g., 11.56 for Silicon).
    *   Set the **Radius Ratio** ($r/a$).
    *   Set the number of **Plane Waves** (Higher values = more accuracy but slower calculation).
    *   Click **Calculate Band Structure**.

The application will display the band diagram and list any found band gaps in the results panel.

## Project Structure

- `pbg_gui.py`: The main entry point containing the GUI logic and plotting code.
- `photonic_crystal.py`: (Required) The core physics module containing the PWE solver and gap finding algorithms.

## Notes

- The calculation runs in a separate thread to keep the GUI responsive.
- $r/a > 0.5$ typically implies overlapping cylinders; the application will warn you if this threshold is exceeded.
