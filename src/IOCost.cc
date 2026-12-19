#include "IOCost.h"
#include "Util.h"



IOOpEstimate estimateHyperslabIO(const std::vector<hsize_t>& datasetDims,
                                  const std::vector<hsize_t>& chunkDims,
                                  const std::vector<hsize_t>& selectionCount,
                                  hsize_t elementSize) {
    IOOpEstimate est{};
    int N = (int)datasetDims.size();
    hsize_t totalElements = product(selectionCount);
    est.totalBytes = totalElements * elementSize;

    if (!chunkDims.empty()) {
        // Chunked dataset: one I/O per chunk touched along each axis.
        // Ceiling division: a partially-covered chunk still costs one transaction.
        hsize_t chunkTransactions = 1;
        for (int i = 0; i < N; i++) {
            // this is just best calculation of ceil(selectionCount[i]/chunkDims[i]):
            hsize_t chunksTouched = (selectionCount[i] + chunkDims[i] - 1) / chunkDims[i];
            chunkTransactions *= std::max((hsize_t)1, chunksTouched);
        }
        est.transactions = chunkTransactions;
        est.bytesPerTransaction = est.transactions ? est.totalBytes / est.transactions : 0;
        return est;
    }

    // CODE FOR CONTINOUS CASE:
    // this code estimates how many blocks (transactions) of how many continues elements (runElements) are written

    // Contiguous dataset. The innermost axis's selected range is ALWAYS one
    // contiguous run on disk, whether or not it covers the full extent of
    // that axis. An outer axis i can be merged into that same run (so that
    // advancing i doesn't start a new transaction) only if every axis faster
    // than i (i.e. i+1 .. N-1) is fully covered -- otherwise consecutive
    // values of axis i land on disk with a gap between them.
    int splitAxis = N - 1; // innermost axis always starts the run
    for (int i = N - 2; i >= 0; i--) {
        if (selectionCount[i + 1] == datasetDims[i + 1]) {
            splitAxis = i; // axis i+1 was fully covered -> axis i merges in too
        } else {
            break;
        }
    }
    hsize_t transactions = 1; // number of separate write transations
    for (int i = 0; i < splitAxis; i++) {
        transactions *= selectionCount[i];
    }
    hsize_t runElements = 1; // number of continous elements in a transation
    for (int i = splitAxis; i < N; i++) {
        runElements *= selectionCount[i];
    }
    est.transactions = transactions;
    est.bytesPerTransaction = runElements * elementSize;
    return est;
}

IOOpEstimate estimateHyperslabRead(const std::vector<hsize_t>& datasetDims,
                                   const std::vector<hsize_t>& chunkDims,
                                   const std::vector<hsize_t>& selectionOffset,
                                   const std::vector<hsize_t>& selectionCount,
                                   hsize_t elementSize) {
    if (chunkDims.empty()) return estimateHyperslabIO(datasetDims, chunkDims, selectionCount, elementSize);

    IOOpEstimate est{1, product(chunkDims) * elementSize, 0};
    for (size_t i = 0; i < chunkDims.size(); i++) {
        if (selectionCount[i] == 0) return IOOpEstimate{};
        // from the offset, so that a tile crossing a chunk boundary counts both chunks (e.g. T = 100)
        const hsize_t firstChunk = selectionOffset[i] / chunkDims[i];
        const hsize_t lastChunk  = (selectionOffset[i] + selectionCount[i] - 1) / chunkDims[i];
        est.transactions *= lastChunk - firstChunk + 1;
    }
    est.totalBytes = est.transactions * est.bytesPerTransaction;
    return est;
}

IOOpEstimate combineEstimates(const IOOpEstimate& a, const IOOpEstimate& b) {
    IOOpEstimate c;
    c.transactions = a.transactions + b.transactions;
    c.totalBytes = a.totalBytes + b.totalBytes;
    c.bytesPerTransaction = c.transactions ? c.totalBytes / c.transactions : 0;
    return c;
}

IOOpEstimate repeatEstimate(const IOOpEstimate& e, hsize_t times) {
    return { e.transactions * times, e.bytesPerTransaction, e.totalBytes * times };
}

bool chunkingPaysOffOnWrite(const std::vector<hsize_t>& swizzledDims4, const std::vector<hsize_t>& chunkDims4,
                            hsize_t stokes, hsize_t depth, hsize_t height, hsize_t width,
                            const IOCostModel& seqWrite, const IOCostModel& randWrite,
                            double minSpeedup,  hsize_t tileSize /*= TILE_SIZE*/ ) {
    const hsize_t xs = std::min(tileSize, width), ys = std::min(tileSize, height);
    auto contig  = estimateHyperslabIO(swizzledDims4, {},         {1, xs, ys, depth}, sizeof(float));
    auto chunked = estimateHyperslabIO(swizzledDims4, chunkDims4, {1, xs, ys, depth}, sizeof(float));

    const IOCostModel& contigModel = (contig.transactions > 1) ? randWrite : seqWrite;
    double tContig  = contigModel.predictSeconds(contig);
    double tChunked = seqWrite.predictSeconds(chunked);

    const hsize_t nTiles = stokes * ((width + tileSize - 1) / tileSize) * ((height + tileSize - 1) / tileSize);
    const double speedup = (tChunked > 0) ? tContig / tChunked : 0.0;
    const bool payOff = tContig > minSpeedup * tChunked;

    std::cout << "--------------------------------------------------------------------------" << std::endl;
    std::cout << "ROTATED DATASET CHUNKING (write side), interior tile {" << xs << ", " << ys << ", " << depth << "}, "
              << nTiles << " tiles in total:" << std::endl;
    std::cout << "  chunk dims        = " << chunkDims4 << std::endl;
    std::cout << "  contiguous : transactions=" << contig.transactions
              << ", bytes/op=" << contig.bytesPerTransaction
              << ", BW=" << contigModel.bandwidthAt(contig.bytesPerTransaction) / 1e6 << " MB/s ("
              << (contig.transactions > 1 ? "random" : "sequential") << " curve)"
              << ", per tile=" << tContig << " s, whole pass ~" << tContig * nTiles << " s" << std::endl;
    std::cout << "  chunked    : transactions=" << chunked.transactions
              << ", bytes/op=" << chunked.bytesPerTransaction
              << ", BW=" << seqWrite.bandwidthAt(chunked.bytesPerTransaction) / 1e6 << " MB/s (sequential curve)"
              << ", per tile=" << tChunked << " s, whole pass ~" << tChunked * nTiles << " s" << std::endl;
    std::cout << "  speedup (contiguous / chunked) = " << speedup << " (threshold " << minSpeedup << ") -> "
              << (payOff ? "chunking pays off on write" : "keep contiguous") << std::endl;
    std::cout << "--------------------------------------------------------------------------" << std::endl;
    return payOff;
}

hsize_t plateauBytes(const IOCostModel& m, double fraction) {
    const auto& c = m.bandwidthCurve;
    if (c.empty()) return 0;
    double peak = 0;
    for (auto& p : c) peak = std::max(peak, p.second);
    const double target = fraction * peak;
    for (size_t i = 0; i < c.size(); i++) {
        if (c[i].second >= target) {
            if (i == 0) return c[0].first;
            double t = (std::log(target) - std::log(c[i-1].second)) / (std::log(c[i].second) - std::log(c[i-1].second));
            return (hsize_t)std::exp(std::log((double)c[i-1].first) + t * (std::log((double)c[i].first) - std::log((double)c[i-1].first)));
        }
    }
    return c.back().first;
}

bool get_io_cost_model(const char* system_name, IOCostModel& readBW, IOCostModel& writeBW, bool use_random_read_write /*=false*/, bool quiet /*=false*/ )
{
   if (!quiet) std::cout << "COST_REPORT for " << system_name << std::endl;

   // page 4 in 20260916_IO_BW_measurements_SETONIX.odt
   if (strncasecmp(system_name, "setonix-ssd", 11) == 0) {
      if (!quiet) printf("BW INFO : using BW measured on SETONIX (SSD/flash partition)\n");

      if (use_random_read_write) {
         writeBW.bandwidthCurve = { // SSD/randwrite_bw_vs_size.txt
            { 4*1024 , 7.26e6 },
            { 64*1024 , 94.3e6 },
            { 1024*1024 , 567e6 },
            { 16*1024*1024 , 1616e6 },
            { 32*1024*1024 , 2047e6 },
            { 64*1024*1024 , 2250e6 },
            { 128*1024*1024 , 2472e6 },
            { 256*1024*1024 , 2568e6 },
            { 512*1024*1024 , 2545e6 },         
         };
      } else {
         writeBW.bandwidthCurve = { // SSD/write_bw_vs_size.txt
            { 4*1024 , 11.8e6 },
            { 64*1024 , 88.0e6 },
            { 1024*1024 , 558e6 },
            { 16*1024*1024 , 1590e6 },
            { 32*1024*1024 , 2003e6 },
            { 64*1024*1024 , 2204e6 },
            { 128*1024*1024 , 2429e6 },
            { 256*1024*1024 , 2415e6 },
            { 512*1024*1024 , 2512e6 }
         };
      }
      if (use_random_read_write) {
         readBW.bandwidthCurve = { // SSD/randread_bw_vs_size.cc
            { 4*1024 , 19.6e6 },
            { 64*1024 , 149e6 },
            { 1024*1024 , 755e6 },
            { 16*1024*1024 , 2091e6 },
            { 32*1024*1024 , 2123e6 },
            { 64*1024*1024 , 2391e6 },
            { 128*1024*1024 , 2374e6 },
            { 256*1024*1024 , 2587e6 },
            { 512*1024*1024 , 2785e6 }
         };
      } else {
         readBW.bandwidthCurve = { // SSD/read_bw_vs_size.cc
            { 4*1024 , 17.8e6 },
            { 64*1024 , 127e6 },
            { 1024*1024 , 464e6 },
            { 16*1024*1024 , 1546e6 },
            { 32*1024*1024 , 1784e6 },
            { 64*1024*1024 , 2072e6 },
            { 128*1024*1024 , 2294e6 },
            { 256*1024*1024 , 2482e6 },
            { 512*1024*1024 , 2569e6 }
         };
      }
      
      return true;
   } else if (strncasecmp(system_name, "setonix", 7) == 0) {
      // see 20260916_IO_BW_measurements_SETONIX.odt
      if (!quiet) printf("BW INFO : using BW measured on SETONIX (normal Luster partition)\n");

      if (use_random_read_write) {
         writeBW.bandwidthCurve = { // randwrite_bw_vs_size.cc
             // MORNING : /scratch less used: 20260916_IO_BW_measurements_SETONIX.odt
             /*{ 4*1024 , 1.597e6 },
             { 64*1024 , 15.9e6 },
             { 1024*1024 , 353e6 },
             { 16*1024*1024 , 1250e6 },
             { 32*1024*1024 , 1308e6 },
             { 64*1024*1024 , 2169e6 },
             { 128*1024*1024 , 610e6 } */                          

             // AFTERNOON : /scratch more busy (more users etc): 20260916_IO_BW_measurements_SETONIX-REPEAT-NON-SSD.odt
             { 4*1024 , 0.0239e6 },
             { 64*1024 , 0.858e6 },
             { 1024*1024 , 50.7e6 },
             { 16*1024*1024 , 156e6 },
             { 32*1024*1024 , 225e6 },
             { 64*1024*1024 , 290e6 },
             { 128*1024*1024 , 652e6 },
             { 256*1024*1024 , 953e6 },
             { 512*1024*1024 , 982e6 }
         };
      } else {
         writeBW.bandwidthCurve = { // write_bw_vs_size.cc
             // MORNING : /scratch less used: 20260916_IO_BW_measurements_SETONIX.odt
             /*{ 4*1024 , 3.773e6 },
             { 64*1024 , 38.2e6 },
             { 1024*1024 , 326e6 },
             { 16*1024*1024 , 1414e6 },
             { 32*1024*1024 , 1491e6 },
             { 64*1024*1024 , 1974e6 },
             { 128*1024*1024 , 2297e6 }*/

             // AFTERNOON : /scratch more busy (more users etc): 20260916_IO_BW_measurements_SETONIX-REPEAT-NON-SSD.odt
             { 4*1024 , 1.376e6 },
             { 64*1024 , 3.445e6 },
             { 1024*1024 , 57.5e6 },
             { 16*1024*1024 , 172e6 },
             { 32*1024*1024 , 280e6 },
             { 64*1024*1024 , 403e6 },
             { 128*1024*1024 , 525e6 },
             { 256*1024*1024 , 1194e6 },
             { 512*1024*1024 , 1350e6 }
         };
      }
      if (use_random_read_write) {
         readBW.bandwidthCurve = { // randread_bw_vs_size.cc
// OLD Friday morning / off-peak :
/*             { 4*1024 , 0.22e6 },
             { 64*1024 , 4.317e6 },
             { 1024*1024 , 24.0e6 },
             { 16*1024*1024 , 3230e6 },
             { 32*1024*1024 , 3771e6 },
             { 64*1024*1024 , 4658e6 },
             { 128*1024*1024 , 5369e6 },
             { 256*1024*1024 , 5863e6 },
             { 512*1024*1024 , 5831e6 }
*/
             // SATURDAY MORNING:
             { 4*1024 , 0.0805e6 },
             { 64*1024 , 3.794e6 },
             { 1024*1024 , 24.6e6 },
             { 16*1024*1024 , 81.5e6 },
             { 32*1024*1024 , 506e6 },
             { 64*1024*1024 , 2079e6 },
             { 128*1024*1024 , 3133e6 },
             { 256*1024*1024 , 3678e6 },
             { 512*1024*1024 , 2981e6 }              
         };
      } else {
         readBW.bandwidthCurve = { // read_bw_vs_size.cc
// OLD Friday morning / off-peak :
/*             { 4*1024 , 8.237e6 },
             { 64*1024 , 22.2e6 },
             { 1024*1024 , 170e6 },
             { 16*1024*1024 , 3379e6 },
             { 32*1024*1024 , 4051e6 },
             { 64*1024*1024 , 4366e6 },
             { 128*1024*1024 , 5271e6 },
             { 256*1024*1024 , 5471e6 },
             { 512*1024*1024 , 6542e6 }*/
             
             // SATURDAY MORNING:
             { 4*1024 , 5.783e6 },
             { 64*1024 , 5.585e6 },
             { 1024*1024 , 29.3e6 },
             { 16*1024*1024 , 2064e6 },
             { 32*1024*1024 , 159e6 },
             { 64*1024*1024 , 2915e6 },
             { 128*1024*1024 , 3053e6 },
             { 256*1024*1024 , 2044e6 },
             { 512*1024*1024 , 3632e6 }
         };
      }
      
      return true;

   }
   
   static bool warned = false;
   if (!quiet && !warned && strcasecmp(system_name, "laptop") != 0) {
       printf("WARNING: system '%s' not recognised -> using laptop/external-HDD curves (use -H setonix / setonix-ssd)\n", system_name);
       warned = true;
   }
   
   if (!quiet) printf("BW INFO : using BW measured on laptop/external-hdd (DEFAULT)\n");

   // if specific system was not found above use the defaults below:  
   // LAPTOP BENCHMARKS on EXTERNAL HDD (see 20260916_IO_BW_measurements.odt) - these are used as default:
   // SEQUENTIAL WRITE (bytes written where the previous write finished)
   // IOCostModel writeBW;
   writeBW.bandwidthCurve = {
       {4*1024,       28.6e6},    // was 20e6,  fio --name=iotest --filename=./fio_benchmark_scratch.dat --size=1G --bs=4k --rw=write --direct=1 --ioengine=libaio --runtime=300 --time_based > write_4k.out 2>&1
       {64*1024,      93.8e6},    // was 150e6, fio --name=iotest --filename=./fio_benchmark_scratch.dat --size=1G --bs=64k --rw=write --direct=1 --ioengine=libaio --runtime=300 --time_based > write_64k.out 2>&1
       {1024*1024,    93.0e6},    // was 600e6, fio --name=iotest --filename=./fio_benchmark_scratch.dat --size=1G --bs=1M --rw=write --direct=1 --ioengine=libaio --runtime=300 --time_based > write_1M.out 2>&1
       {16*1024*1024, 94.3e6},    // was 1100e6,fio --name=iotest --filename=./fio_benchmark_scratch.dat --size=1G --bs=16M --rw=write --direct=1 --ioengine=libaio --runtime=300 --time_based > write_16M.out 2>&1 
       {32*1024*1024, 93.1e6},    // fio --name=iotest --filename=./fio_benchmark_scratch.dat --size=1G --bs=32M --rw=write --direct=1 --ioengine=libaio --runtime=300 --time_based > write_32M.out 2>&1
       {64*1024*1024, 93.8e6},    // fio --name=iotest --filename=./fio_benchmark_scratch.dat --size=1G --bs=64M --rw=write --direct=1 --ioengine=libaio --runtime=300 --time_based > write_64M.out 2>&1
       {128*1024*1024,93.1e6}     // fio --name=iotest --filename=./fio_benchmark_scratch.dat --size=1G --bs=128M --rw=write --direct=1 --ioengine=libaio --runtime=300 --time_based > write_128M.out 2>&1 
   };
   
   if (use_random_read_write) {
      // RANDOM WRITES (bytes written at random position of the file)
      // IOCostModel writeBW;
      writeBW.bandwidthCurve = {
          {4*1024,      2.556e6}, // was 20e6, fio --name=iotest --filename=./fio_benchmark_scratch.dat --size=1G --bs=4k --rw=randwrite --direct=1 --ioengine=libaio --runtime=300 --time_based > randwrite_4k.out 2>&1
          {64*1024,      22.8e6}, // was 150e6, fio --name=iotest --filename=./fio_benchmark_scratch.dat --size=1G --bs=64k --rw=randwrite --direct=1 --ioengine=libaio --runtime=300 --time_based > randwrite_64k.out 2>&1
          {1024*1024,    80.4e6}, // was 600e6, fio --name=iotest --filename=./fio_benchmark_scratch.dat --size=1G --bs=1M --rw=randwrite --direct=1 --ioengine=libaio --runtime=300 --time_based > randwrite_1M.out 2>&1
          {16*1024*1024, 70.0e6}, // was 1100e6, fio --name=iotest --filename=./fio_benchmark_scratch.dat --size=1G --bs=16M --rw=randwrite --direct=1 --ioengine=libaio --runtime=300 --time_based > randwrite_16M.out 2>&1
          {32*1024*1024, 76.3e6}, // fio --name=iotest --filename=./fio_benchmark_scratch.dat --size=1G --bs=32M --rw=randwrite --direct=1 --ioengine=libaio --runtime=300 --time_based > randwrite_32M.out 2>&1
          {64*1024*1024, 82.0e6}, // fio --name=iotest --filename=./fio_benchmark_scratch.dat --size=1G --bs=64M --rw=randwrite --direct=1 --ioengine=libaio --runtime=300 --time_based > randwrite_64M.out 2>&1
          {128*1024*1024,80.9e6}  // fio --name=iotest --filename=./fio_benchmark_scratch.dat --size=1G --bs=128M --rw=randwrite --direct=1 --ioengine=libaio --runtime=300 --time_based > randwrite_128M.out 2>&1
      };
   }

   // LAPTOP BENCHMARKS on EXTERNAL HDD:
   // SEQUENTIAL READ (bytes read where the previous write finished)
   // IOCostModel readBW;
   readBW.bandwidthCurve = {
       {4*1024,       26.1e6},    // was 20e6,  fio --name=iotest --filename=./fio_benchmark_scratch.dat --size=1G --bs=4k --rw=read --direct=1 --ioengine=libaio --runtime=300 --time_based > read_4k.out 2>&1
       {64*1024,      91.9e6},    // was 150e6, fio --name=iotest --filename=./fio_benchmark_scratch.dat --size=1G --bs=64k --rw=read --direct=1 --ioengine=libaio --runtime=300 --time_based > read_64k.out 2>&1 
       {1024*1024,    92.4e6},    // was 600e6, fio --name=iotest --filename=./fio_benchmark_scratch.dat --size=1G --bs=1M --rw=read --direct=1 --ioengine=libaio --runtime=300 --time_based > read_1M.out 2>&1
       {16*1024*1024, 88.8e6},    // was 1100e6,fio --name=iotest --filename=./fio_benchmark_scratch.dat --size=1G --bs=16M --rw=read --direct=1 --ioengine=libaio --runtime=300 --time_based > read_16M.out 2>&1
       {32*1024*1024, 90.2e6},    // fio --name=iotest --filename=./fio_benchmark_scratch.dat --size=1G --bs=32M --rw=read --direct=1 --ioengine=libaio --runtime=300 --time_based > read_32M.out 2>&1
       {64*1024*1024, 88.5e6},    // fio --name=iotest --filename=./fio_benchmark_scratch.dat --size=1G --bs=64M --rw=read --direct=1 --ioengine=libaio --runtime=300 --time_based > read_64M.out 2>&1
       {128*1024*1024,91.4e6}     // fio --name=iotest --filename=./fio_benchmark_scratch.dat --size=1G --bs=128M --rw=read --direct=1 --ioengine=libaio --runtime=300 --time_based > read_128M.out 2>&1
   };
   
   if (use_random_read_write) {
      // RANDOM READS (bytes read at random position of the file)
      // IOCostModel readBW;
      readBW.bandwidthCurve = {
          {4*1024,      0.384e6}, // was 20e6, fio --name=iotest --filename=./fio_benchmark_scratch.dat --size=1G --bs=4k --rw=randread --direct=1 --ioengine=libaio --runtime=300 --time_based > randread_4k.out 2>&1
          {64*1024,      6.541e6}, // was 150e6, fio --name=iotest --filename=./fio_benchmark_scratch.dat --size=1G --bs=64k --rw=randread --direct=1 --ioengine=libaio --runtime=300 --time_based > randread_64k.out 2>&1
          {1024*1024,    48.3e6}, // was 600e6, fio --name=iotest --filename=./fio_benchmark_scratch.dat --size=1G --bs=1M --rw=randread --direct=1 --ioengine=libaio --runtime=300 --time_based > randread_1M.out 2>&1
          {16*1024*1024, 85.7e6}, // was 1100e6, fio --name=iotest --filename=./fio_benchmark_scratch.dat --size=1G --bs=16M --rw=randread --direct=1 --ioengine=libaio --runtime=300 --time_based > randread_16M.out 2>&1
          {32*1024*1024, 86.4e6}, // fio --name=iotest --filename=./fio_benchmark_scratch.dat --size=1G --bs=32M --rw=randread --direct=1 --ioengine=libaio --runtime=300 --time_based > randread_32M.out 2>&1
          {64*1024*1024, 86.0e6}, // fio --name=iotest --filename=./fio_benchmark_scratch.dat --size=1G --bs=64M --rw=randread --direct=1 --ioengine=libaio --runtime=300 --time_based > randread_64M.out 2>&
          {128*1024*1024,90.6e6}  //  // fio --name=iotest --filename=./fio_benchmark_scratch.dat --size=1G --bs=128M --rw=randread --direct=1 --ioengine=libaio --runtime=300 --time_based > randread_128M.out 2>&1
      };
   }
    
   return true;
}


void addTiledRotationPhases(IOCostBreakdown& result,
                            hsize_t stokes, hsize_t depth, hsize_t height, hsize_t width,
                            const IOCostModel& readModel, const IOCostModel& writeModel,
                            const std::vector<hsize_t>& swizzledChunks, hsize_t tileSize /* = TILE_SIZE*/) {
    if (depth <= 1) return; // no rotation pass at all in this case

    std::vector<hsize_t> standardDims = {stokes, depth, height, width};
    // DATA is chunked only if both image dims are >= TILE_SIZE (as in Converter.cc)
    std::vector<hsize_t> chunkDims    = useChunks({height, width}) ? std::vector<hsize_t>{1, 1, TILE_SIZE, TILE_SIZE}
                                                                   : std::vector<hsize_t>{};
    std::vector<hsize_t> swizzledDims = {stokes, width, height, depth};
    std::vector<hsize_t> statsZDims   = {stokes, height, width};

    PhaseAccumulator readAcc, writeAcc, statsZAcc;
    std::vector<hsize_t> statsZChunks = {1, std::min((hsize_t)tileSize, height), std::min((hsize_t)tileSize, width)};

    // Mirrors the real tile grid loop exactly, so boundary tiles (smaller
    // than TILE_SIZE) get their own, correctly-sized cost lookup instead
    // of being averaged in with interior tiles.
    for (hsize_t xOffset = 0; xOffset < width; xOffset += tileSize) {
        hsize_t xSize = std::min(tileSize, width - xOffset);
        for (hsize_t yOffset = 0; yOffset < height; yOffset += tileSize) {
            hsize_t ySize = std::min(tileSize, height - yOffset);

            auto r = estimateHyperslabRead(standardDims, chunkDims, {0, 0, yOffset, xOffset},
                                           {1, depth, ySize, xSize}, sizeof(float));
            readAcc.add(repeatEstimate(r, stokes), readModel);

            auto w = estimateHyperslabIO(swizzledDims, swizzledChunks, {1, xSize, ySize, depth}, sizeof(float)); // was {}                                          
            writeAcc.add(repeatEstimate(w, stokes), writeModel);

            const hsize_t basicElemSizes[] = {4, 4, 4, 4, 8};
            for (auto es : basicElemSizes) {
                auto s = estimateHyperslabIO(statsZDims, statsZChunks, {1, ySize, xSize}, es);
                statsZAcc.add(repeatEstimate(s, stokes), writeModel);
            }
        }
    }

    result.phases.push_back(readAcc.toPhase("3rd pass: standardDataSet tile read"));
    result.phases.push_back(writeAcc.toPhase(std::string("3rd pass: swizzledDataSet tile write") +
                                             (swizzledChunks.empty() ? " (contiguous)" : " (chunked)")));
    result.phases.push_back(statsZAcc.toPhase("3rd pass: statsZ tile write"));
}

// ---------------------------------------------------------------------------------------------------
// Quick file-system probe (-P), RECORD ONLY -- see IOCost.h and docs/io_cost_calibration.md section 5.
// Writes go to a temporary file next to the output file (same directory -> same Lustre striping/OSTs),
// reads come from the input FITS file. Each test stops at its operation count or its time cap, whichever
// comes first; writes are buffered (like the converters' HDF5 writes) and followed by one fsync, which is
// included in the measured time. Nothing here changes the predictions or the converter choice.
// ---------------------------------------------------------------------------------------------------
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <random>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <sys/time.h>
#include <sys/uio.h>
#include <climits>

namespace {

double unixNow() {
    struct timeval tv;
    gettimeofday(&tv, nullptr);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}

double secondsSince(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// One operation of n bytes may be larger than the buffer: the same buffer is passed several times in one
// pwritev/preadv call, so a 256 MiB operation is still a single system call while the probe's memory stays
// at bufSize (the probe buffer would otherwise show up in PEAK_RSS_MB of small conversions).
size_t fillIov(std::vector<struct iovec>& iov, const char* buf, size_t bufSize, size_t n) {
    iov.clear();
    size_t total = 0;
    while (total < n && iov.size() < (size_t)IOV_MAX) {
        size_t len = std::min(bufSize, n - total);
        iov.push_back({ (void*)buf, len });
        total += len;
    }
    return total;
}

bool fullPwrite(int fd, const char* buf, size_t bufSize, size_t n, off_t off) {
    std::vector<struct iovec> iov;
    while (n > 0) {
        fillIov(iov, buf, bufSize, n);
        ssize_t w = pwritev(fd, iov.data(), (int)iov.size(), off);
        if (w < 0) { if (errno == EINTR) continue; return false; }
        n -= w; off += w; // the data pattern does not matter, so a partial write just continues with the rest
    }
    return true;
}

bool fullPread(int fd, char* buf, size_t bufSize, size_t n, off_t off) {
    std::vector<struct iovec> iov;
    while (n > 0) {
        fillIov(iov, buf, bufSize, n);
        ssize_t r = preadv(fd, iov.data(), (int)iov.size(), off);
        if (r < 0) { if (errno == EINTR) continue; return false; }
        if (r == 0) return false; // end of file
        n -= r; off += r;
    }
    return true;
}

void finishResult(IOProbeResult& r, const IOCostModel& curve) {
    const double bytes = (double)r.ops * r.bytesPerOp;
    r.mbPerSec = (r.totalSec > 0) ? bytes / r.totalSec / 1e6 : 0;
    r.curveMbPerSec = curve.bandwidthAt(r.bytesPerOp) / 1e6;
    r.factor = (r.curveMbPerSec > 0) ? r.mbPerSec / r.curveMbPerSec : 0;
}

// random=true : ops at random aligned offsets within [0, spanBytes); random=false : consecutive ops from 0
bool probeWrite(const std::string& path, IOProbeResult& r, hsize_t maxOps, hsize_t spanBytes, bool random,
                double timeCapSec, const char* buf, size_t bufSize, std::mt19937_64& rng) {
    int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
        std::cout << "WARNING : IO_PROBE cannot create " << path << " (" << strerror(errno) << ") -> write probe skipped" << std::endl;
        return false;
    }
    const hsize_t slots = std::max<hsize_t>(1, spanBytes / r.bytesPerOp);
    std::uniform_int_distribution<hsize_t> pick(0, slots - 1);
    bool ok = true;
    r.unixTime = unixNow();
    auto t0 = std::chrono::steady_clock::now();
    for (hsize_t i = 0; i < maxOps; i++) {
        off_t off = (off_t)((random ? pick(rng) : i) * r.bytesPerOp);
        if (!fullPwrite(fd, buf, bufSize, r.bytesPerOp, off)) { ok = false; break; }
        r.ops++;
        if (secondsSince(t0) > timeCapSec) break;
    }
    r.bufferedSec = secondsSince(t0);
    if (ok && fsync(fd) != 0) ok = false;
    r.totalSec = secondsSince(t0);
    close(fd);
    unlink(path.c_str());
    if (!ok) std::cout << "WARNING : IO_PROBE write error on " << path << " (" << strerror(errno) << ")" << std::endl;
    return ok;
}

bool probeRead(const std::string& path, IOProbeResult& r, hsize_t maxOps, bool random, double timeCapSec,
               char* buf, size_t bufSize, std::mt19937_64& rng) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        std::cout << "WARNING : IO_PROBE cannot open " << path << " (" << strerror(errno) << ") -> read probe skipped" << std::endl;
        return false;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || (hsize_t)st.st_size < r.bytesPerOp) { close(fd); return false; }
    const hsize_t slots = (hsize_t)st.st_size / r.bytesPerOp;
    maxOps = std::min(maxOps, slots);
    std::uniform_int_distribution<hsize_t> pick(0, slots - 1);
    // offsets chosen first, so that they can be dropped from the client page cache before timing
    // (the campaigns re-read the same input file; POSIX_FADV_DONTNEED is advisory, a very high read
    //  factor means the page cache was hit anyway)
    std::vector<off_t> offs;
    const hsize_t first = random ? 0 : pick(rng) % (slots - maxOps + 1);
    for (hsize_t i = 0; i < maxOps; i++) offs.push_back((off_t)((random ? pick(rng) : first + i) * r.bytesPerOp));
    fdatasync(fd); // DONTNEED does not drop dirty pages (e.g. an input file that was only just written)
    for (off_t o : offs) posix_fadvise(fd, o, r.bytesPerOp, POSIX_FADV_DONTNEED);
    bool ok = true;
    r.unixTime = unixNow();
    auto t0 = std::chrono::steady_clock::now();
    for (off_t o : offs) {
        if (!fullPread(fd, buf, bufSize, r.bytesPerOp, o)) { ok = false; break; }
        r.ops++;
        if (secondsSince(t0) > timeCapSec) break;
    }
    r.bufferedSec = r.totalSec = secondsSince(t0);
    close(fd);
    return ok;
}

} // namespace

std::vector<IOProbeResult> runIOProbe(const std::string& outputFileName, const std::string& inputFileName,
                                      const char* system_name) {
    IOCostModel seqRead, seqWrite, randRead, randWrite;
    get_io_cost_model(system_name, seqRead, seqWrite, false, true);
    get_io_cost_model(system_name, randRead, randWrite, true, true);

    const hsize_t KiB = 1024, MiB = 1024 * 1024;
    const size_t bufSize = 64 * MiB; // transient, freed before the conversion starts; larger ops reuse it (fullPwrite)
    std::vector<char> buf(bufSize);
    for (size_t i = 0; i < bufSize; i++) buf[i] = (char)(i * 2654435761u >> 24); // non-zero, not trivially compressible
    std::mt19937_64 rng(std::random_device{}());
    const std::string tmp = outputFileName + ".ioprobe." + std::to_string(getpid());

    std::cout << "--------------------------------------------------------------------------" << std::endl;
    std::cout << "IO_PROBE (record only, does not change the predictions) for system " << system_name
              << ": writes to " << tmp << ", reads from " << inputFileName << std::endl;
    auto t0 = std::chrono::steady_clock::now();

    std::vector<IOProbeResult> out;
    struct WriteTest { const char* name; hsize_t size, ops, span; bool random; double cap; const IOCostModel* curve; };
    const WriteTest wtests[] = {
        { "write_16KiB_random", 16 * KiB, 4096, 256 * MiB, true,  2.0, &randWrite }, // swizzled writes of small-depth cubes;
                                                                                       // 64 MiB so the final fsync does not dominate
        { "write_1MiB_random",  1 * MiB,  64, 1024 * MiB, true,  3.0, &randWrite }, // standard/swizzled tile writes of medium cubes
        { "write_16MiB_seq",    16 * MiB,  8,    0,       false, 2.0, &seqWrite  }, // fills the gap between 1 and 64 MiB
        { "write_64MiB_seq",    64 * MiB,  4,    0,       false, 4.0, &seqWrite  }, // large block / strip writes
        { "write_256MiB_seq",  256 * MiB,  2,    0,       false, 4.0, &seqWrite  }, // very large block writes
    };
    for (const auto& t : wtests) {
        IOProbeResult r; r.name = t.name; r.bytesPerOp = t.size; r.type = t.random ? "write-random" : "write-seq";
        if (probeWrite(tmp, r, t.ops, t.span, t.random, t.cap, buf.data(), bufSize, rng) && r.ops > 0) {
            finishResult(r, *t.curve);
            out.push_back(r);
        }
    }
    struct ReadTest { const char* name; hsize_t size, ops; bool random; double cap; const IOCostModel* curve; };
    const ReadTest rtests[] = {
        { "read_1MiB_random", 1 * MiB, 32, true,  2.0, &randRead }, // tile reads
        { "read_16MiB_seq",  16 * MiB,  8, false, 2.0, &seqRead  }, // fills the gap between 1 and 64 MiB
        { "read_64MiB_seq",  64 * MiB,  4, false, 3.0, &seqRead  }, // FITS block reads
        { "read_256MiB_seq", 256 * MiB, 2, false, 4.0, &seqRead  }, // very large FITS block reads (skipped if the input is smaller)
    };
    for (const auto& t : rtests) {
        IOProbeResult r; r.name = t.name; r.bytesPerOp = t.size; r.type = t.random ? "read-random" : "read-seq";
        if (probeRead(inputFileName, r, t.ops, t.random, t.cap, buf.data(), bufSize, rng) && r.ops > 0) {
            finishResult(r, *t.curve);
            out.push_back(r);
        }
    }

    // permanent record: one line per test appended to a text file kept across runs, for plotting the state of
    // the file system over time. Default: fits2idia_ioprobe.txt in the output directory; FITS2IDIA_IOPROBE_FILE
    // overrides it ("-" = no file). The first 4 columns are the curve points (block size, bandwidth) with a time stamp.
    std::string probeFile;
    if (const char* env = getenv("FITS2IDIA_IOPROBE_FILE")) {
        probeFile = env;
    } else {
        const auto slash = outputFileName.find_last_of('/');
        probeFile = (slash == std::string::npos ? std::string("") : outputFileName.substr(0, slash + 1)) + "fits2idia_ioprobe.txt";
    }
    if (!probeFile.empty() && probeFile != "-" && !out.empty()) {
        struct stat st;
        const bool isNew = (stat(probeFile.c_str(), &st) != 0 || st.st_size == 0);
        char host[256] = "unknown";
        gethostname(host, sizeof(host) - 1);
        std::ostringstream lines;
        if (isNew) {
            lines << "# TYPE UNIXTIME BLOCK_SIZE_MB BYTES_PER_SEC CURVE_BYTES_PER_SEC OPS TOTAL_SEC BUFFERED_SEC SYSTEM HOST JOBID OUTPUT\n";
        }
        const char* job = getenv("SLURM_JOB_ID");
        char buf[512];
        for (const auto& r : out) {
            snprintf(buf, sizeof(buf), "%s %.3f %.6f %.6e %.6e %llu %.6f %.6f %s %s %s %s\n",
                     r.type.c_str(), r.unixTime, r.bytesPerOp / (1024.0 * 1024.0), r.mbPerSec * 1e6, r.curveMbPerSec * 1e6,
                     (unsigned long long)r.ops, r.totalSec, r.bufferedSec, system_name, host, job ? job : "-", outputFileName.c_str());
            lines << buf;
        }
        // one write() with O_APPEND, so that lines of runs appending at the same time do not interleave
        int fd = open(probeFile.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
        const std::string text = lines.str();
        if (fd < 0 || write(fd, text.data(), text.size()) != (ssize_t)text.size()) {
            std::cout << "WARNING : IO_PROBE cannot append to " << probeFile << " (" << strerror(errno) << ")" << std::endl;
        } else {
            std::cout << "IO_PROBE results appended to " << probeFile << std::endl;
        }
        if (fd >= 0) close(fd);
    }

    std::ostringstream summary;
    for (const auto& r : out) {
        std::cout << "IO_PROBE : " << r.name << " ops=" << r.ops << " bytes/op=" << r.bytesPerOp
                  << " buffered=" << r.bufferedSec << " s total=" << r.totalSec << " s -> " << r.mbPerSec
                  << " MB/s, curve " << r.curveMbPerSec << " MB/s, factor " << r.factor << std::endl;
        summary << " " << r.name << "=" << r.factor;
    }
    std::cout << "IO_PROBE_SUMMARY : probe_time=" << secondsSince(t0) << " s, factors (measured/curve):" << summary.str() << std::endl;
    std::cout << "--------------------------------------------------------------------------" << std::endl;
    return out;
}
