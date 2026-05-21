# SearchViG: Optimal Vision GNNs via Ramanujan Spectral Optimization (LOG 2025)

[PDF](https://openreview.net/pdf?id=cmEzgaYIJC)

Mustafa Munir, Md Mostafijur Rahman, Xiwen Wei, Yuedong Yang, and Radu Marculescu

# Overview
This repository contains the source code for SearchViG: Optimal Vision GNNs via Ramanujan Spectral Optimization


## Installation

```
conda install pytorch==1.12.1 torchvision==0.13.1 torchaudio==0.12.1 cudatoolkit=11.6 -c pytorch -c conda-forge
```
```
conda install mpi4py
```
```
pip install -r requirements.txt
```


## GCS workflow
This repository includes a graph-construction search script, `GCS_Search.py`, which finds the best graph construction method and `K` values by maximizing adjacency spectral gap.

1. Run the graph search script with your chosen image subset and search space.
2. Inspect `GCS_results.txt` for the best method and `K` values per resolution.
3. Update `models/searchvig.py`:
   - `graph_conv_types` should be driven by the GCS output.
   - `K` should be updated to match the selected stage-wise values.
4. Only the graph construction methods selected by GCS need to be reflected in `models/searchvig.py`; the search space can include additional candidate constructors that are not used in the final model.

Example search command:
```
python GCS_Search.py --num_images 500 --k_axial 1 2 4 8 --k_neighbor 3 5 9
```

### Citation

```
@InProceedings{SearchViG_LOG,
  title={SearchViG: Optimal Vision GNNs via Ramanujan Spectral Optimization},
  author={Munir, Mustafa and Rahman, Md Mostafijur and Wei, Xiwen and Yang, Yuedong and Marculescu, Radu},
  booktitle={The Fourth Learning on Graphs Conference},
  year={2025}
}
```

