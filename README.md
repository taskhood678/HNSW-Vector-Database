# C++ HNSW Vector Database

This is a custom C++ implementation of a Vector Database using the Hierarchical Navigable Small World (HNSW) algorithm. I built this completely from scratch to understand how modern AI vector search actually works under the hood. 

The goal of the project was to move from a basic O(N) brute-force linear search to an O(log N) graph traversal, allowing for real-time querying of large datasets.

## Features & What I Learned

* **Graph-Based Search:** Implemented a multi-layer graph structure that skips over 99% of the dataset to find nearest neighbors, drastically reducing search time while keeping recall accuracy high.
* **Memory Management:** I intentionally avoided raw pointers (`new`/`delete`) and used flat `std::vector` arrays to improve CPU cache locality. The project relies on modern C++ RAII principles to automatically prevent memory leaks.
* **Disk Persistence:** Added binary file I/O (`std::ifstream` / `std::ofstream`) so the graph can be saved to the hard drive and loaded instantly, rather than rebuilding the index every time the program runs. Included defensive checks to prevent memory allocation crashes from corrupted files.
* **Custom CLI:** Built a simple terminal interface to interact with the database in real-time.

## How It Works

The search process is broken into two main phases:
1. **The Drop:** A greedy algorithm travels across the sparse upper layers of the graph to quickly get into the correct general "neighborhood" of the query vector.
2. **The Search:** Once at the bottom layer, it uses a dual-heap (Min-Max) Breadth-First Search to accurately find the closest matches without getting stuck in local minimums.

## Benchmarks

I benchmarked the engine on my local machine using 128-dimensional vectors compiled with the `-O3` optimization flag. 

One of the most interesting things I learned was that for very small datasets (like 10,000 vectors), brute force is actually highly competitive because the entire dataset fits inside the CPU's ultra-fast L3 cache. The HNSW algorithm really shows its power once the dataset gets massive.

| Dataset Size | Brute Force O(N) | HNSW O(log N) | Speedup |
| :--- | :--- | :--- | :--- |
| 10,000 | [e.g., 2.4 ms] | [e.g., 1.9 ms] | **[e.g., 1.2x]** |
| 100,000 | [e.g., 25.1 ms] | [e.g., 2.1 ms] | **[e.g., 12x]** |
| 250,000 | [e.g., 62.5 ms] | [e.g., 2.3 ms] | **[e.g., 27x]** |

## How to Run

Compile the project using G++ with optimizations enabled:

```bash
g++ -O3 main.cpp -o vdb
./vdb