[![Run Notebook](https://github.com/eisenhauerIO/projects-businss-decisions/actions/workflows/run-notebook.yml/badge.svg)](https://github.com/eisenhauerIO/projects-businss-decisions/actions/workflows/run-notebook.yml)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

## ECON 481 project
by Dawson Berkey
The notebook project.ipynb contains a replication project by Dawson Berkey. It replicates the results from the following paper:

* Angrist and Lavy
 (1999). [Using Maimonides' rule to estimate the effect of class size on scholastic achievement](https://economics.mit.edu/sites/default/files/publications/Using%20Maimonides%20Rule%20To%20Estimate%20the%20Effect%20of%20Cl.pdf). *The Quarterly Journal of Economics*.

Angrist and Lavy (1999) examine the effects of class size on student test score outcomes using a discontinuity design. The analysis is based of 3rd, 4th, and 5th grade students in Israel across multiple school districts and evaluates whether class size improves or hinders test scores. The study found generally that smaller class sizes increase test scores for fifth graders reading and math test scores (more evidence on reading scores, less on math), improve fourth grade reading test scores, and are indifferent on 3rd grade students. This effect offers insight to how school systems assign classes and can help understand the demand for teachers given a student population to help increase test scores.

## Files
The original stata files are available in Angrist's data achive https://economics.mit.edu/people/faculty/josh-angrist/angrist-data-archive. The project replicates the code through python syntax

`final4.dta` and `final5.dta` are the datasets used in replication, data for 3rd grade were not available and therefore excluded. These files must be in a folder called `data` to run the code properly.

`tables.py` is an auxiliary file that includes functions for calculating Moulton correction of standard errors and code that is used to replicate the tables in Angrist and Lavy (1999).

`plots.py` is an auxiliary file that includes code to plot one of the figures in the report.

`files` This folder includes all the tables from the original paper for ease of access.

### How to run:
To run the jupyter notebook, 
1. Creat the environment from file through `conda env create -f environment.yml`
2. Activate it through `conda activate projects-student-template`
3. Open `project.ipynb` and run all cells.

