#!/bin/sh
# Downloads the raw files into data/raw.
set -e
cd "$(dirname "$0")/raw"
mkdir -p common_cold killingley

# CMU Common Cold Project, aggregated five-study set and codebook.
# Read and accept the data-sharing agreement first:
# https://www.cmu.edu/common-cold-project/data/data-sharing-agreement/index.html
# https://doi.org/10.1184/RDL/1502013
curl -L -o common_cold/FIVE_STUDY_DATA.xlsx https://ndownloader.figshare.com/files/8757916
curl -L -o common_cold/AGGREGATED_CODEBOOK_092015.pdf https://ndownloader.figshare.com/files/8757904

# Killingley et al. preprint, Extended Figure 4 a and b (vector PDFs)
# https://doi.org/10.21203/rs.3.rs-1121993/v1
curl -L -o killingley/extended_fig4a.pdf https://assets-eu.researchsquare.com/files/rs-1121993/v1/64fc88e83a7f391a0482d97d.pdf
curl -L -o killingley/extended_fig4b.pdf https://assets-eu.researchsquare.com/files/rs-1121993/v1/e72456613f3129a0e4c84bf3.pdf
