# Synthetic Torus: JL Lemma Geodesic Distortion Analysis

## Overview

This module analyses Johnson-Lindenstrauss (JL) lemma failures on the flat torus T^2. Points are sampled uniformly on a torus with radii R=4.0, r=1.5, embedded into R^50 via trigonometric harmonics with Gaussian noise, and then projected to R^25 using a random Gaussian matrix. The analysis compares projected Euclidean distances against intrinsic geodesic distances on the torus.

The core finding is that linear projections preserve ambient Euclidean distances (as guaranteed by JL) but systematically distort geodesic distances. At tolerance epsilon=0.1, approximately 78% of all pairwise geodesic distances are distorted beyond JL bounds, and this rate is consistent across sample sizes (n=150 and n=250), confirming the obstruction is geometric rather than statistical.

## Directory Structure

```
synthetic_torus/
├── code/
│   └── torus_analysis.py           # Generates both figures and both tables
├── figures/
│   ├── jl_torus_n150.pdf/png       # Figure: n=150 (cool blue theme)
│   └── jl_torus_n250.pdf/png       # Figure: n=250 (warm earth theme)
└── README.md
```

## Figures

Each figure contains 4 panels:

- **(a) 3D Torus**: Sampled points on the torus surface, coloured by mean distortion.
- **(b) Distortion vs Geodesic**: Hexbin density plot with binned mean and standard deviation overlay, showing that distortion increases with geodesic distance.
- **(c) Distortion Distribution**: Histogram of pairwise distortions with mean and median markers.
- **(d) JL Failure Rate**: Failure rate rho(epsilon) as a continuous curve with annotated values at epsilon = 0.1, 0.2, 0.3, 0.5.

## Table 1: Distortion Statistics

| Statistic          | n = 150 | n = 250 |
|--------------------|---------|---------|
| Mean E[delta]      | 0.542   | 0.535   |
| Median Med[delta]  | 0.244   | 0.246   |
| Std sigma[delta]   | 1.314   | 1.518   |
| Pairwise distances | 11,175  | 31,125  |

## Table 2: Failure Rates

| Tolerance epsilon | n = 150 | n = 250 |
|-------------------|---------|---------|
| 0.1               | 77.4%   | 78.5%   |
| 0.2               | 57.1%   | 57.9%   |
| 0.3               | 42.2%   | 41.6%   |
| 0.5               | 26.1%   | 24.1%   |

## Statistical Methods

- **Cohen's d** effect size (distortion magnitude vs null)
- **Kolmogorov-Smirnov** test for normality of distortion distribution
- **Skewness and kurtosis** of distortion distribution
- **Linear trend** of distortion vs geodesic distance (binned regression slope)
- **Failure rate** computation at multiple epsilon thresholds

## Experimental Parameters

- Manifold: flat torus T^2, radii R=4.0, r=1.5
- Ambient dimension D = 50
- Projection dimension k = 25
- Sample sizes: n = 150, n = 250
- Noise level: sigma = 0.2
- Geodesic metric: sqrt((R * delta_theta)^2 + (r * delta_phi)^2)
- Projection: Gaussian random matrix Phi with entries ~ N(0, 1/k)

## Distortion Metric

Relative geodesic distortion for each pair (i, j):

    delta_ij = |D'_ij - G_ij| / G_ij

where D'_ij is the projected Euclidean distance and G_ij is the geodesic distance. The failure rate at tolerance epsilon is the fraction of pairs where delta_ij > epsilon.

## Usage

```bash
python synthetic_torus/code/torus_analysis.py
```

All outputs are saved to `synthetic_torus/figures/`. Tables are printed to stdout.
