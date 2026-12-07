# The Precision Trap: GPA Reporting Reform and Course Choice

A Python simulation of how GPA reporting precision can change students' course-choice incentives. This repository accompanies an undergraduate team research project at Tsinghua University.

## Background

In late 2025, Tsinghua University changed GPA reporting precision from two decimal places to one, aiming to reduce competition over small grade differences. The research asks whether this change might also discourage students from choosing challenging courses.

Reporting precision affects more than how a number looks. Rounding can change the perceived benefits of moving into a higher GPA band and the risks of falling into a lower one. Students' psychological reference points may also shift. The project examines how these changes interact with knowledge gains, learning costs, and individual ability.

## What the code does

The model represents students as individual decision makers choosing between an easier and a harder course. Each student compares:

- GPA-related utility, including reference dependence, loss aversion, and probability weighting;
- knowledge gained from the course;
- the effort required to complete it.

Behavioral parameters estimated through the research questionnaire are embedded in the script. The simulation compares reporting increments of `0.01` and `0.1`, using a shared ability sample for the two regimes. It also includes regime-specific reference points and stochastic individual characteristics.

The full script contains the `Student` class, grade-probability calculations, utility and choice functions, a `main()` entry point, and the original visualization routines. Outputs include course-selection shares, ability thresholds, choice transitions, reference-point comparisons, utility decompositions, and sensitivity heatmaps.

## Research purpose

The accompanying study reports a model-based shift toward easier courses after coarser GPA reporting, with responses varying across ability levels and GPA boundaries. The simulation helps examine the mechanisms behind these patterns and compare possible consequences of evaluation rules. Its purpose is to support discussion of education policy and institutional incentives.

These are simulated scenarios, not direct causal estimates of students' actual responses to the reform. The broader research also includes questionnaire design and parameter estimation; individual questionnaire responses are not included in this repository.

## Run the simulation

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the complete script:

```bash
python gpa_reform_simulation.py
```

The script prints summary statistics and generates multiple figures. Some sensitivity scans are computationally intensive. In an interactive plotting environment, close each figure window to continue when needed.

The main simulation uses 40,000 students. The heatmap scan retains its original separate setting of 100 students per grid point. The simulation does not set a random seed, so percentages and figures can vary between runs. Chinese comments, docstrings, and display text have been translated into English, with a few explanatory comments added. Apart from the main cohort size, the original code, numerical settings, calculations, and program flow are preserved.

## Files

- `gpa_reform_simulation.py`: complete simulation and visualization code, with English comments and display text.
- `requirements.txt`: required Python packages.

The project is based on the research report *The Precision Trap: Restructuring Student Course-Choice Decisions Under Tsinghua's GPA Reform* (original report in Chinese).
