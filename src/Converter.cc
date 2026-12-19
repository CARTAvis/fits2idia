/* This file is part of the FITS to IDIA file format converter: https://github.com/idia-astro/fits2idia
   Copyright 2019, 2020, 2021 the Inter-University Institute for Data Intensive Astronomy (IDIA)
   SPDX-License-Identifier: GPL-3.0-or-later
*/

#include "Converter.h"
#include <regex>

bool Converter::rotatedDatasetChunking = false;
bool Converter::rotatedDatasetChunkingForce = false;
hsize_t Converter::maxSwizzledChunkBytes = 64000000ULL; // 64 MB default
std::vector<hsize_t> Converter::rotatedChunkOverride;

Converter::Converter(std::string inputFileName, std::string outputFileName, bool progress, bool zMips) : timer(), progress(progress), zMips(zMips), swapStokesFreqAxis(false), n_io_blocks(1), 
  rotation_tile_size(TILE_SIZE) {
    TIMER(timer.start("Setup"););
    
    openFitsFile(&inputFilePtr, inputFileName);
    
    long dims[4];
    
    getFitsDims(inputFilePtr, N, dims);
    
    // check relevant FITS keywords if the axis order is STOKES,FREQ -> swap is required:
    checkIfSwapAxisRequired();
        
    stokes = N == 4 ? dims[3] : 1;
    depth = N >= 3 ? dims[2] : 1;
    if ( swapStokesFreqAxis ) {
       stokes = N >= 4 ? dims[2] : 1;
       depth = N == 4 ? dims[3] : 1;
    }
    height = dims[1];
    width = dims[0];
    
    swizzledName = N == 3 ? "ZYX" : "ZYXW";    
    standardDims = trimAxes({stokes, depth, height, width}, N);
    tileDims = trimAxes({1, 1, TILE_SIZE, TILE_SIZE}, N);
    
    numBins = int(std::max(std::sqrt(width * height), 2.0));
    DEBUG(std::cout << "Stokes = " << stokes << ", depth = " << depth << ", image dimensions " << height << " x " << width << " , swizzledName = " << swizzledName.c_str() << " , numBins = " << numBins << std::endl;);
    
    // STATS OBJECTS

    auto statsXYDims = trimAxes({stokes, depth}, N - 2);
    statsXY = Stats(statsXYDims, numBins);
    
    if (depth > 1) {
        swizzledDims = trimAxes({stokes, width, height, depth}, N);
        statsZ = Stats(trimAxes({stokes, height, width}, N - 1));
        auto statsXYZDims = trimAxes({stokes}, N - 3);
        statsXYZ = Stats(statsXYZDims, numBins);
    }
    
    // MIPMAPS
    mipMaps = MipMaps(standardDims, tileDims, zMips);
    
    // Prepare output file
    this->outputFileName = outputFileName;
    tempOutputFileName = outputFileName + ".tmp";        
}

Converter::~Converter() {
    // TODO this is probably unnecessary; the file object destructor should close the file properly.
    outputFile.close();
    closeFitsFile(inputFilePtr);
}

bool Converter::includeDataset(const char* dataset)
{
   if (output_datasets.empty()) {
      return true;
   }

   auto it = output_datasets.find(dataset);   
   if (it != output_datasets.end()) {
      return it->second;
   }
   
   return false;
}

void Converter::ParseExcludeIncludeOptions( std::string exclude_list, std::string include_list ) {
   output_datasets.clear();
   
   std::stringstream ss(include_list);
   std::string item;
   
   // first parse list of includes:
   if( include_list.size() ) {
      // std::getline with ',' extracts tokens directly
      while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            output_datasets[item] = true;
        }
      }
   }
   
   // now parse the excluded datasets:
   std::stringstream ss2(exclude_list);
   if( exclude_list.size() ) {
      // std::getline with ',' extracts tokens directly
      while (std::getline(ss2, item, ',')) {
        if (!item.empty()) {
            // output_datasets[item] = true;
            auto it = output_datasets.find(item);
            
            // if found in the list set flag to false, otherwise do nothing as the
            // specific dataset will not be present in the list of included datasets:
            if (it != output_datasets.end()) {
              it->second = false;
            }
        }
      }
   }
   
}

// auto_mode = true  : every candidate is fitted in the memory limit (n_io_blocks = -1 -> searched)
// auto_mode = false : candidates are compared as they are with the fixed n_io_blocks (-T auto -B N); the converters
//                     sizing their buffers from the memory limit (fast-limited, micro) are still sized by setMemoryLimit
std::unique_ptr<Converter> Converter::getOptimalConverter(std::string inputFileName, std::string outputFileName, bool progress, bool zMips, int memoryLimitInMb, bool auto_mode, int n_io_blocks, const std::string& systemName) {
    hsize_t memoryLimit = memoryLimitInMb*1e6; // memory limit in bytes

    struct Candidate {
        std::string name;
        std::unique_ptr<Converter> ptr;
        bool canUse = false;
        bool selectable = true;  // false: evaluated and listed in the comparison table, but never selected (deprecated)
        MemoryUsage mem;
        std::function<void(int)> setMemoryLimit; // empty if the converter has no memory-limit setter
    };
    std::vector<Candidate> candidates;

    // Construct + evaluate one converter. Generic lambda (C++14) so checkMemoryUsage() and
    // reportMemoryAndExecTime() are called on the derived type, exactly as before.
    auto evaluate = [&](const char* name, auto* p, std::function<void(int)> setLimit) {
        Candidate c;
        c.name = name;
        c.ptr.reset(p);
        // estimates below select the converter and cache the rotated chunk dimensions -> system name must be known here:
        p->setSystemName(systemName.c_str());
        if (n_io_blocks > 0 && p->usesIOBlocks()) {
            p->setIOBlocks(n_io_blocks); // fixed block size (-B), with or without -a
        }
        if (!auto_mode) {
            // no memory adjustment: size fast-limited / micro as an explicit -T would (getConverter)
            if (memoryLimitInMb > 0 && setLimit) {
                setLimit(memoryLimitInMb);
            }
        }
        c.canUse = p->checkMemoryUsage(n_io_blocks, memoryLimit, auto_mode); // -1: n_io_blocks found automatically
        c.mem = p->reportMemoryAndExecTime();
        c.setMemoryLimit = std::move(setLimit);
        candidates.push_back(std::move(c));
    };

    auto* micro = new MicroMemoryConverter(inputFileName, outputFileName, progress, zMips);
    evaluate("MICRO", micro, [micro](int mb) { micro->setMemoryLimit(mb); });

//    evaluate("SLOW", new SlowConverter(inputFileName, outputFileName, progress, zMips), nullptr);
//    evaluate("FAST", new FastConverter(inputFileName, outputFileName, progress, zMips), nullptr);

    auto* fastlimited = new FastConverterLimitedMemory(inputFileName, outputFileName, progress, zMips);
    evaluate("FAST-LIMITED", fastlimited, [fastlimited](int mb) { fastlimited->setMemoryLimit(mb); });

//    auto* smartfast = new SmartFastConverter(inputFileName, outputFileName, progress, zMips);
//    evaluate("SMART-FAST", smartfast, [smartfast](int mb) { smartfast->setMemoryLimit(mb); });

    auto* smartfast2p = new SmartFastTwoPassConverter(inputFileName, outputFileName, progress, zMips);
    evaluate("SMART-FAST-TWO-PASS", smartfast2p, [smartfast2p](int mb) { smartfast2p->setMemoryLimit(mb); });

    // spatial (SmartConverter, -T spatial) is deprecated (2026-12-17): on the l02 tests it was level with TwoPass at
    // 33 GB and slower from 74 GB up, and it never fitted where MICRO did not. Still evaluated, so its prediction is
    // listed in the comparison table, but auto never selects it. It remains available with an explicit -T spatial.
    auto* smartc = new SmartConverter(inputFileName, outputFileName, progress, zMips);
    evaluate("SMART", smartc, [smartc](int mb) { smartc->setMemoryLimit(mb); });
    candidates.back().selectable = false;

    // A candidate is valid if it may be selected, fits in memory and has a real time estimate
    // (exec_time_sec == 0 means estimateIO() is not implemented for that class).
    auto isValid = [](const Candidate& c) { return c.selectable && c.canUse && c.mem.exec_time_sec > 0.0; };

    // valid first, then fastest, then least memory; stable_sort keeps declaration order on ties
    std::stable_sort(candidates.begin(), candidates.end(), [&](const Candidate& a, const Candidate& b) {
        if (isValid(a) != isValid(b)) return isValid(a);
        if (a.mem.exec_time_sec != b.mem.exec_time_sec) return a.mem.exec_time_sec < b.mem.exec_time_sec;
        return a.mem.total < b.mem.total;
    });

    auto best = candidates.begin();
    if (!isValid(*best)) {
        // nothing usable -> fall back to MicroMemoryConverter. With enough memory for one channel it
        // reads/writes whole channels (SlowConverter's I/O pattern); below that it degrades to
        // chunk-aligned row blocks instead of failing.
        best = std::find_if(candidates.begin(), candidates.end(),
                            [](const Candidate& c) { return c.name == "MICRO"; });
        std::cout << "WARNING : no converter fits the memory limit with a valid time estimate -> falling back to MICRO" << std::endl;
    }

    printf("-----------------------------------------------------------------------\n");
    printf("COMPARISON OF CONVERTERS (sorted by predicted execution time):\n");
    printf("-----------------------------------------------------------------------\n");
    for (const auto& c : candidates) {
        // the suffix comes after [sec], so parsers reading the first fields are not affected
        printf("%s %-20s : %d %12.3f [MB] %10.3f [sec]%s\n", (&c == &*best) ? "*" : " ",
               c.name.c_str(), c.canUse, c.mem.total/1e6, c.mem.exec_time_sec,
               c.selectable ? "" : " (deprecated, not selected)");
    }
    printf("-----------------------------------------------------------------------\n");

    // needed also in auto_mode: checkMemoryUsage() fits the converter, but only this stores the limit in it
    if (memoryLimitInMb > 0 && best->setMemoryLimit) {
        best->setMemoryLimit(memoryLimitInMb);
    }
    std::cout << "DEBUG : selected " << best->name << " converter (" << best->mem.exec_time_sec
              << " sec, " << best->mem.total/1e6 << " MB)" << std::endl;

    return std::move(best->ptr); // the other candidates are destroyed (and their FITS files closed) here
}

std::unique_ptr<Converter> Converter::getConverter(std::string inputFileName, std::string outputFileName, eSmartConverterType smarttype, bool progress, bool zMips, int memoryLimitInMb, bool auto_mode, int n_io_blocks, const std::string& systemName) {
    // -T auto (the default): compare all converters and pick the fastest one which fits
    if (smarttype == eAutoSelectedSmartConverter) {
        DEBUG(std::cout << "DEBUG : -T auto -> selecting the optimal converter (auto_mode = " << auto_mode << ", n_io_blocks = " << n_io_blocks << ")" << std::endl;);
        return getOptimalConverter(inputFileName, outputFileName, progress, zMips, memoryLimitInMb, auto_mode, n_io_blocks, systemName);
    }

    SmartConverter* ptr = NULL; // twopass, micro and spatial all derive from SmartConverter
    switch (smarttype) {
        case eFastMemoryLimitedConverter:
            DEBUG(std::cout << "DEBUG : -T fast-limited -> using FastConverterLimitedMemory object with memory limit = " << memoryLimitInMb << " MB" << std::endl;);
            {
                FastConverterLimitedMemory* p = new FastConverterLimitedMemory(inputFileName, outputFileName, progress, zMips);
                p->setMemoryLimit(memoryLimitInMb);
                return std::unique_ptr<Converter>(p);
            }
        case eSmartConverterChannelParallelTwoPass:
        case eSmartConverterChannelParallel:
            ptr = new SmartFastTwoPassConverter(inputFileName, outputFileName, progress, zMips);
            DEBUG(std::cout << "DEBUG : using SmartFastTwoPassConverter object" << std::endl;);
            break;
        case eSmartMicroMemoryConverter:
            ptr = new MicroMemoryConverter(inputFileName, outputFileName, progress, zMips);
            DEBUG(std::cout << "DEBUG : using MicroMemoryConverter object" << std::endl;);
            break;
        case eSmartConverterSpatialParallel:
            std::cout << "WARNING : -T spatial is deprecated: kept for manual use only, -T auto does not select it "
                      << "(-T twopass or micro are usually as fast or faster)" << std::endl;
            ptr = new SmartConverter(inputFileName, outputFileName, progress, zMips);
            DEBUG(std::cout << "DEBUG : using SmartConverter object" << std::endl;);
            break;
        case eInvalidConverterType:
            throw "Invalid converter type (-T)";
        default:
            // no silent fallback: an unhandled type here is a programming error
            std::cerr << "ERROR : getConverter : unhandled converter type " << smarttype << std::endl;
            throw "Unhandled converter type";
    }
    DEBUG(std::cout << "DEBUG : converter memory limit = " << memoryLimitInMb << " MB, smarttype = " << smarttype << std::endl;);
    ptr->setMemoryLimit(memoryLimitInMb);
    return std::unique_ptr<Converter>(ptr);
}

void Converter::setSystemName(const char* system_name )
{
   if (system_name && system_name[0]) {
      systemName = system_name;
   }
}

MemoryUsage Converter::reportMemoryAndExecTime()
{
   MemoryUsage m = reportMemoryUsage();   

   m.exec_time_sec = reportExecTime();
   
   return m;
}

double Converter::reportExecTime()
{
   // predict execution time:
   IOCostModel readModel, writeModel;
   get_io_cost_model(systemName.c_str(), readModel, writeModel ); // NULL -> SystemName, for example "SETONIX" to get specific BW
   IOCostBreakdown iocost = estimateIO(stokes, depth, height, width, numBins, readModel, writeModel );
   iocost.print();
   
   return iocost.totalSeconds();
}

MemoryUsage Converter::reportMemoryUsage() {
    MemoryUsage m = calculateMemoryUsage();
    
    std::cout << std::endl;
    std::cout << "--------------------------------------------------------------------------" << std::endl;
    std::cout << "Converter type: " << getConverterType();
    if (usesIOBlocks()) {
        std::cout << " n_io_blocks = " << n_io_blocks;
    }
    std::cout << std::endl;
    std::cout << "APPROXIMATE MEMORY REQUIREMENTS:" << std::endl;    
    hsize_t maxAllocationBytes = 0;
    std::string maxAllocationDataset = "";
    for (auto& kv : m.sizes) {
        std::cout << kv.first << ":\t" << kv.second * 1e-9 << " GB" << std::endl;
        if (kv.second > maxAllocationBytes) {
            maxAllocationDataset = kv.first;
            maxAllocationBytes = kv.second;
        }
    }

    std::cout << "MAX ALLOCATION:\t" << maxAllocationBytes * 1e-9 << "GB" << " required for " << maxAllocationDataset << std::endl;    
    std::cout << "TOTAL ALLOCATION  :\t" << m.total * 1e-9 << "GB" << m.note << std::endl;
    double total_ram_gb = m.total * 1e-9 * 1.1;
    std::cout << "TOTAL RAM REQUIRED:\t" << "Add additional 10% of RAM or SLURM job limit: --mem " << total_ram_gb << "GB" << std::endl;    
    
    return m;
}

void Converter::getDimensions( hsize_t& _stokes, hsize_t& _depth, hsize_t& _height, hsize_t& _width ) {
   _stokes = stokes;
   _depth  = depth;
   _height = height;
   _width  = width;
}

bool Converter::ReduceMemoryUsage( hsize_t memoryLimit, int max_iter /*=10*/ ) {
   std::cout << "ERROR : function is not implemented for this class" << std::endl;
   return false;
}

// Name of a header keyword after swapping axes 3 and 4 (STOKES,FREQ -> FREQ,STOKES), unchanged if it
// does not refer to axis 3 or 4. Covers the per-axis keywords (incl. NAXISn and alternate WCS
// letters, e.g. CTYPE3A), both indices of the PCi_j / CDi_j matrices and the axis index of PVi_m / PSi_m.
static std::string swapStokesFreqKeyword(const std::string& name) {
    static const std::regex axisKeyword("(NAXIS|CTYPE|CRVAL|CDELT|CRPIX|CUNIT|CROTA|CNAME|CRDER|CSYER)([34])([A-Z]?)");
    static const std::regex matrixKeyword("(PC|CD)([0-9]+)_([0-9]+)([A-Z]?)");
    static const std::regex parameterKeyword("(PV|PS)([0-9]+)_([0-9]+)([A-Z]?)");
    auto swapAxis = [](const std::string& axis) -> std::string { return axis == "3" ? "4" : (axis == "4" ? "3" : axis); };

    std::smatch m;
    if (std::regex_match(name, m, axisKeyword)) {
        return m[1].str() + swapAxis(m[2].str()) + m[3].str();
    }
    if (std::regex_match(name, m, matrixKeyword)) {
        return m[1].str() + swapAxis(m[2].str()) + "_" + swapAxis(m[3].str()) + m[4].str();
    }
    if (std::regex_match(name, m, parameterKeyword)) {
        return m[1].str() + swapAxis(m[2].str()) + "_" + m[3].str() + m[4].str();
    }
    return name;
}

bool Converter::checkIfSwapAxisRequired() {
    int numAttributes;
    readFitsHeader(inputFilePtr, numAttributes);

    bool bFreqAxisFound = false;

    swapStokesFreqAxis = false;
    // Check if both STOKES and FREQ axis are present and the order is STOKES,FREQ:
    for (int i = 1; i <= numAttributes; i++) {
       std::string attributeName;
       std::string attributeValue;
       readFitsAttribute(inputFilePtr, i, attributeName, attributeValue);
       DEBUG(std::cout << "|" << attributeName.c_str() << "| = |" << attributeValue.c_str() << "|" << std::endl;);

       if (attributeName == "CTYPE3" && attributeValue.find("STOKES") != std::string::npos) {
          std::cout << "INFO : detected 3rd axis CTYPE3 = STOKES" << std::endl;
          swapStokesFreqAxis = true;
       }
       if (attributeName == "CTYPE4" && attributeValue.find("FREQ") != std::string::npos) {
          std::cout << "INFO : detected 4th axis CTYPE4 = FREQ" << std::endl;
          bFreqAxisFound = true;
       }
    }
    if (swapStokesFreqAxis) {
       if (!bFreqAxisFound) {
          swapStokesFreqAxis = false; // If Stokes is 3rd axis, but 4th axis is not frequency -> no swap
       }
    }
    std::cout << "INFO : swapStokesFreqAxis = " << swapStokesFreqAxis << std::endl;
    
    return swapStokesFreqAxis;
}

void Converter::DebugDimsAndParameters( const std::vector<hsize_t>& swizzledDims, const std::vector<hsize_t>& swizzledChunkDims, const H5::DataSet& swizzledDataSet ) {
   // DEBUG: verify swizzledDims and swizzledChunkDims line up axis-for-axis
   std::cout << "DEBUG swizzledDims       = [";
   for (auto d : swizzledDims) std::cout << d << " ";
   std::cout << "]" << std::endl;
        
   std::cout << "DEBUG swizzledChunkDims  = [";
   for (auto d : swizzledChunkDims) std::cout << d << " ";
   std::cout << "]" << std::endl;
        
   H5::DSetCreatPropList actualPropList = swizzledDataSet.getCreatePlist();
   if (actualPropList.getLayout() == H5D_CHUNKED) {
      int rank = swizzledDims.size();
      std::vector<hsize_t> actualChunkDims(rank);
      actualPropList.getChunk(rank, actualChunkDims.data());

      std::cout << "DEBUG actual chunk dims from dataset = [";
      for (auto d : actualChunkDims) std::cout << d << " ";
          std::cout << "]" << std::endl;
   } else {
      std::cout << "DEBUG WARNING: swizzledDataSet is NOT chunked!" << std::endl;
   }
       
   // --- DEBUG: print current chunk cache settings for swizzledDataSet ---
   H5::DSetAccPropList currentAccessPlist = swizzledDataSet.getAccessPlist();
   size_t rdccNumSlots = 0;
   size_t rdccNumBytes = 0;
   double rdccW0 = 0.0;
   currentAccessPlist.getChunkCache(rdccNumSlots, rdccNumBytes, rdccW0);

   DEBUG(std::cout << "DEBUG chunk cache: nslots=" << rdccNumSlots
             << " nbytes=" << rdccNumBytes << " (" << (rdccNumBytes / 1e6) << " MB)"
             << " w0=" << rdccW0 << std::endl;);
   // --- END DEBUG ---

}

const std::vector<hsize_t>& Converter::getSwizzledChunkDims() {
    if (!swizzledChunkDimsChosen) {
        swizzledChunkDims4 = chooseSwizzledChunkDims();
        swizzledChunkDimsChosen = true;
    }
    return swizzledChunkDims4;
}

std::vector<hsize_t> Converter::chooseSwizzledChunkDims() {    
    if (!rotatedDatasetChunking || depth <= 1) return {};   // -F and -K set rotatedDatasetChunking too
    const hsize_t T = rotation_tile_size;

    // FAST / FAST-LIMITED-MEMORY write whole cubes or full-height strips: already contiguous, never chunk
    if (strncmp(getConverterType(), "FAST", 4) == 0) {
        std::cout << "INFO: rotated dataset chunking (-C/-F/-K) is not used by the " << getConverterType()
                  << " converter (its writes are already contiguous)" << std::endl;
        return {};
    }

    // -K: explicit chunk shape -- no read guard, no sizing; write comparison printed for information only
    if (!rotatedChunkOverride.empty()) {
        const hsize_t cw = std::min(rotatedChunkOverride[0], width);
        const hsize_t ch = std::min(rotatedChunkOverride[1], height);
        const hsize_t cd = (rotatedChunkOverride.size() > 2) ? std::min(rotatedChunkOverride[2], depth) : depth;
        std::vector<hsize_t> chunkDims4 = {1, cw, ch, cd};
        const hsize_t chunkBytes = cw * ch * cd * sizeof(float);

        if (chunkBytes >= (4ULL << 30)) {
            throw "Rotated chunk requested with -K is >= 4 GB (HDF5 chunk size limit)";
        }
        if (cw != rotatedChunkOverride[0] || ch != rotatedChunkOverride[1] ||
            (rotatedChunkOverride.size() > 2 && cd != rotatedChunkOverride[2])) {
            std::cout << "INFO: -K chunk dims clipped to the dataset dimensions" << std::endl;
        }
        
        // NEW: chunks should be written whole by one rotation tile (T x T x depth).
        // OK if the chunk dim divides T, or if the image is no larger than one tile in that
        // direction and the chunk spans it entirely.
        auto alignedToTiles = [T](hsize_t c, hsize_t dim) {
            return (T % c == 0) || (dim <= T && c == dim);
        };
        if (!alignedToTiles(cw, width) || !alignedToTiles(ch, height)) {
            std::cout << "WARNING: -K chunk " << cw << "x" << ch << " is not aligned with the " << T << "x" << T
                      << " rotation tiles -> chunks will be written partially by several tiles (slower writes)" << std::endl;
        }
        
        const hsize_t chunksPerSpectrum = (depth + cd - 1) / cd;
        std::cout << "INFO: -K: explicit rotated chunk dims " << chunkDims4 << " = " << chunkBytes / 1e6 << " MB, "
                  << chunksPerSpectrum << " chunk(s) per spectrum" << std::endl;
        if (chunksPerSpectrum > 4) {
            std::cout << "WARNING: -K: each spectrum spans " << chunksPerSpectrum << " chunks, expect slow spectral profiles" << std::endl;
        }

        IOCostModel seqRead, seqWrite, randRead, randWrite;
        get_io_cost_model(systemName.c_str(), seqRead, seqWrite, false);
        get_io_cost_model(systemName.c_str(), randRead, randWrite, true);
        chunkingPaysOffOnWrite({stokes, width, height, depth}, chunkDims4, stokes, depth, height, width,
                               seqWrite, randWrite, 2.00, T ); // result ignored -- printed for comparison only
        return chunkDims4;
    }
        
    const bool force = rotatedDatasetChunkingForce;

    IOCostModel seqRead, seqWrite, randRead, randWrite;
    get_io_cost_model(systemName.c_str(), seqRead, seqWrite, false);
    get_io_cost_model(systemName.c_str(), randRead, randWrite, true);

    // 1. chunk sizing: all remaining converters write full-depth tiles, so chunks span the full
    //    depth (one chunk per spectrum). Cap set by the read side, shrink x first
    //    (CARTA reads favour y-generous shapes).
    hsize_t cw = std::min((hsize_t)T, width), ch = std::min((hsize_t)T, height);
    while (cw * ch * depth * sizeof(float) > maxSwizzledChunkBytes && (cw > 1 || ch > 1)) {
        if (cw > 16 || ch == 1) cw = std::max((hsize_t)1, cw / 2);
        else                     ch = std::max((hsize_t)1, ch / 2);
    }
    std::vector<hsize_t> chunkDims4 = {1, cw, ch, depth};
    const hsize_t chunkBytes = cw * ch * depth * sizeof(float);

    if (chunkBytes > maxSwizzledChunkBytes) {
        std::cout << "WARNING: chunk size limit " << maxSwizzledChunkBytes / 1e6 << " MB is smaller than one "
                  << depth << "-channel spectrum -> using " << chunkDims4 << std::endl;
    }
    std::cout << "INFO: candidate rotated chunk " << chunkDims4 << " = " << chunkBytes / 1e6 << " MB"
              << " (cap " << maxSwizzledChunkBytes / 1e6 << " MB, write plateau "
              << plateauBytes(seqWrite) / 1e6 << " MB)" << std::endl;

    // 2. write-side gate. Always printed; decides only without -F.
    const std::vector<hsize_t> swizzledDims4 = {stokes, width, height, depth};
    bool payOff = chunkingPaysOffOnWrite(swizzledDims4, chunkDims4, stokes, depth, height, width, seqWrite, randWrite, 2.0, T);
    if (!payOff) {
        if (!force) return {};
        std::cout << "INFO: -F: chunking although the predicted write speedup is below the threshold" << std::endl;
    }

    std::cout << "INFO: chunking rotated dataset with chunk dims " << chunkDims4
              << (force ? " (forced, -F)" : "") << std::endl;
    return chunkDims4;
}

void Converter::convert() {
    // CREATE OUTPUT FILE
    
    // TODO dataset variables should be local and passed into the copy function?
    auto start = std::chrono::high_resolution_clock::now();
    
    outputFile = H5::H5File(tempOutputFileName, H5F_ACC_TRUNC);
    outputGroup = outputFile.createGroup("0");
    
    std::vector<hsize_t> chunkDims;
    if (useChunks(standardDims)) {
        chunkDims = tileDims;
    }
    
    H5::FloatType floatType(H5::PredType::NATIVE_FLOAT);
    floatType.setOrder(H5T_ORDER_LE);
    createHdf5Dataset(standardDataSet, outputGroup, "DATA", floatType, standardDims, chunkDims);
    
    statsXY.createDatasets(outputGroup, "XY");

    if (depth > 1) {
        statsXYZ.createDatasets(outputGroup, "XYZ");
        // statsZ.createDatasets(outputGroup, "Z");
        hsize_t zT = rotation_tile_size;   // == TILE_SIZE for all converters except MICRO-MEMORY
        hsize_t zChunkHeight = std::min(zT, height);
        hsize_t zChunkWidth  = std::min(zT, width);
        statsZ.createDatasets(outputGroup, "Z", trimAxes({1, zChunkHeight, zChunkWidth}, N - 1));
        
        auto swizzledGroup = outputGroup.createGroup("SwizzledData");
        // We use this name in papers because it sounds more serious. :)
        outputGroup.link(H5L_TYPE_HARD, "SwizzledData", "PermutedData");
        
        const auto& chunk4 = getSwizzledChunkDims();
        auto swizzledChunkDims = chunk4.empty() ? EMPTY_DIMS : trimAxes(chunk4, N);
        createHdf5Dataset(swizzledDataSet, swizzledGroup, swizzledName, floatType, swizzledDims, swizzledChunkDims);
        DebugDimsAndParameters(swizzledDims, swizzledChunkDims, swizzledDataSet);
    }
    
    mipMaps.createDatasets(outputGroup);
    
    // COPY HEADERS
    
    TIMER(timer.start("Headers"););
    
    writeHdf5Attribute(outputGroup, "SCHEMA_VERSION", std::string(SCHEMA_VERSION));
    writeHdf5Attribute(outputGroup, "HDF5_CONVERTER", std::string(HDF5_CONVERTER));
    writeHdf5Attribute(outputGroup, "HDF5_CONVERTER_VERSION", std::string(HDF5_CONVERTER_VERSION));
    writeHdf5Attribute(outputGroup, "HDF5_CONVERTER_TYPE", getConverterType() );
    if (swapStokesFreqAxis) {
        // the FITS file had axis order STOKES,FREQ; DATA and the axis keywords below are stored as FREQ,STOKES
        writeHdf5Attribute(outputGroup, "HDF5_STOKES_FREQ_SWAPPED", (int64_t)1);
    }

    int numAttributes;
    readFitsHeader(inputFilePtr, numAttributes);
    
    // IMPORTANT: This is 1-indexed!
    for (int i = 1; i <= numAttributes; i++) {
        std::string attributeName;
        std::string attributeValue;
        readFitsAttribute(inputFilePtr, i, attributeName, attributeValue);
        // keyword name in the FITS file, used to read string values (attributeName may be swapped below)
        const std::string fitsKeywordName = attributeName;
 
        if (swapStokesFreqAxis) {
           // Stokes is the 3rd axis and Freq the 4th -> store the axis keywords with axes 3 and 4 swapped
           attributeName = swapStokesFreqKeyword(attributeName);
           if (attributeName != fitsKeywordName) {
              std::cout << "INFO : swapping attribute " << fitsKeywordName << " -> " << attributeName << std::endl;
           }
        }
        
        if (attributeName.empty() || attributeName.find("COMMENT") == 0 || attributeName.find("HISTORY") == 0) {
            // TODO we should actually do something about these
        } else {
            if (outputGroup.attrExists(attributeName)) {
                std::cout << "Warning: Skipping duplicate attribute '" << attributeName << "'" << std::endl;
            } else {
                bool parsingFailure(false);
                
                if (attributeValue.length() >= 2 && attributeValue.find('\'') == 0 &&
                    attributeValue.find_last_of('\'') == attributeValue.length() - 1) {
                    // STRING
                    std::string attributeValueStr;
                    readFitsStringAttribute(inputFilePtr, fitsKeywordName, attributeValueStr);
                    writeHdf5Attribute(outputGroup, attributeName, attributeValueStr);
                    DEBUG(std::cout << "Written attribute " << attributeName.c_str() << " = " << attributeValueStr.c_str() << std::endl;);
                } else if (attributeValue == "T" || attributeValue == "F") {
                    // BOOLEAN
                    bool attributeValueBool = (attributeValue == "T");
                    writeHdf5Attribute(outputGroup, attributeName, attributeValueBool);
                } else if (attributeValue.find('.') != std::string::npos) {
                    // TRY TO PARSE AS DOUBLE
                    try {
                        double attributeValueDouble = std::stod(attributeValue);
                        writeHdf5Attribute(outputGroup, attributeName, attributeValueDouble);
                    } catch (const std::invalid_argument& ia) {
                        std::cout << "Warning: could not parse attribute '" << attributeName << "' as a float." << std::endl;
                        parsingFailure = true;
                    } catch (const std::out_of_range& e) {
                        // Special handling for subnormal numbers
                        long double attributeValueLongDouble = std::stold(attributeValue);
                        double attributeValueDouble = (double) attributeValueLongDouble;
                        writeHdf5Attribute(outputGroup, attributeName, attributeValueDouble);
                        
                        std::ostringstream ostream;
                        ostream.precision(13);
                        ostream << attributeValueDouble;
                        std::string original(attributeValue);
                        std::string round_trip(ostream.str());
                        transform(original.begin(), original.end(), original.begin(), ::toupper);
                        transform(round_trip.begin(), round_trip.end(), round_trip.begin(), ::toupper);
                                                
                        if (original != round_trip) {
                            std::cout << "Warning: the value of attribute  '" << attributeName << "' is not representable as a normalised double precision floating point number. Some precision has been lost.\nOriginal string representation:\n'" << original << "'\nFinal string representation:\n'" << round_trip << "'" << std::endl;
                        }
                    }
                } else {
                    // TRY TO PARSE AS INTEGER
                    try {
                        int64_t attributeValueInt = std::stoll(attributeValue);
                        writeHdf5Attribute(outputGroup, attributeName, attributeValueInt);
                    } catch (const std::invalid_argument& ia) {
                        std::cout << "Warning: could not parse attribute '" << attributeName << "' as an integer." << std::endl;
                        parsingFailure = true;
                    } catch (const std::out_of_range& e) {
                        std::cout << "Warning: integer attribute '" << attributeName << "' does not fit in 64 bits -> stored as a string." << std::endl;
                        parsingFailure = true;
                    }
                }
                
                if (parsingFailure) {
                    // FALL BACK TO STRING
                    writeHdf5Attribute(outputGroup, attributeName, attributeValue);
                }
            }
        }
    }
    
    // MAIN CONVERSION AND CALCULATION FUNCTION

    copyAndCalculate();
            
    TIMER(timer.print(product(standardDims)););
    
    // Rename from temp file
    rename(tempOutputFileName.c_str(), outputFileName.c_str());
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = ms_d(end - start);
    std::cout << "Execution of entire Converter::convert took: " << duration.count() << " milliseconds = " << duration.count()/1000.00 << " seconds" << std::endl;
}

bool Converter::checkMemory(hsize_t memoryLimit, bool auto_mode ) {
    hsize_t predictedTotal = this->calculateMemoryUsage().total;
    std::cout << "Required predicted memory " << predictedTotal * 1e-9 << "GB vs. memory limit of " << memoryLimit * 1e-9 << "GB." << std::endl;

    if (predictedTotal > memoryLimit) {
        bool ok = false;
        if (auto_mode) {
            std::cout << "WARNING: Required predicted memory exceeds memory limit" << std::endl;
            std::cout << "This is automatic mode -> trying to reduce the required memory limit to continue processing" << std::endl;
            // std::cout << "WARNING : this is not fully implemented yet -> exiting now!" << std::endl;
                    
            if( this->ReduceMemoryUsage( memoryLimit, 10 ) ) {
                predictedTotal = this->calculateMemoryUsage().total;
                std::cout << "SUCCESS : reduced memory usage to " << predictedTotal * 1e-9 << "GB whcich is below the limit of " << memoryLimit * 1e-9 << "GB." << std::endl;
                ok = true;
             }
/*        } else {
            std::cerr << "Approximate memory requirement of " << predictedTotal * 1e-9 << "GB exceeds configured memory limit of " << memoryLimit * 1e-9 << "GB." << std::endl;
            std::cerr << "Suggestion: try using -a option to automatically reduce the required memory usage." << std::endl;*/
        } 
              
        if( !ok ) {
           std::cout << "WARNING : Approximate memory requirement of " << predictedTotal * 1e-9 << "GB exceeds configured memory limit of " << memoryLimit * 1e-9 << "GB." << std::endl;
           if (auto_mode && usesIOBlocks()) {
              std::cout << "INFO : -a could not fit n_io_blocks = " << n_io_blocks << " in the memory limit -> a smaller block will be tried (if possible)" << std::endl;
           } else if (autoModeCanReduceMemory()) {
              std::cout << "Suggestion: try using -a option to automatically reduce the required memory usage." << std::endl;
           }
           return false;
        }
    }
    
    return true;
}

bool Converter::checkMemoryUsage( int n_io_blocks, hsize_t memoryLimit, bool auto_mode )
{
   // if number of blocks is unspecified, first establish what it should be based on available memory
   // (not for converters ignoring n_io_blocks - they only need the memory check at the end of this function):
   if (n_io_blocks <= 0 && this->usesIOBlocks()) {
      hsize_t _stokes, _depth, _height, _width;
      this->getDimensions( _stokes, _depth,  _height, _width );
      VERBOSE(1, std::cout << "INFO checkMemoryUsage : N blocks <= 0 -> finding number of blocks automatically" << std::endl;);
      VERBOSE(1, std::cout << "INFO checkMemoryUsage, image dimensions are : stokes x depth x height x width = " << _stokes << " x " << _depth << " x " << _height << " x " << _width << std::endl;);

      if (memoryLimit <= 0) {
         // when there is no memory limit just set N blocks to number of channels (entire image like in FastConveretr):
         this->setIOBlocks(_depth);
         VERBOSE(1, std::cout << "INFO checkMemoryUsage : no memory limit -> setting n_io_blocks = " << _depth << " = number of channels" << std::endl;);
      } else {
         // there is memory limit -> check what number of blocks we can do at once and try to use the maximum one 
         // hence going from largest (depth) down 
         int n_io_blocks = _depth;         
         while( n_io_blocks > 0 ) {
            VERBOSE(1, std::cout << "INFO checkMemoryUsage : comparing estimated memory requirements against the limit for n_io_blocks = " << n_io_blocks << std::endl;);
            this->setIOBlocks(n_io_blocks);
            this->resetMemoryTuning( n_io_blocks > 1 );
            bool ret = checkMemory(memoryLimit, auto_mode);
            if( ret ) {
               hsize_t predictedTotal = this->calculateMemoryUsage().total; // prints its own MEMORY_ESTIMATE lines
               std::cout << "INFO : checkMemoryUsage: using n_io_blocks = " << n_io_blocks << " , " << this->memoryTuningInfo()
                         << " , predicted memory = " << predictedTotal * 1e-9 << " GB" << std::endl;
               return ret;
            }
            
            n_io_blocks = n_io_blocks / 2;
         }
         
      }
   }   
   

   bool ret = true;
   if (memoryLimit > 0) {
       ret = checkMemory(memoryLimit, auto_mode);
   }
   
   return ret;
}


IOCostBreakdown Converter::estimateIO(hsize_t stokes, hsize_t depth, hsize_t height, hsize_t width, hsize_t numBins, const IOCostModel& readModel, const IOCostModel& writeModel)
{
   std::cout << "ERROR : virtual method Converter::estimateIO not implemented in this class !" << std::endl;
   
   IOCostBreakdown result;
   return result;
}

