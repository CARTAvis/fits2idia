/* This file is part of the FITS to IDIA file format converter: https://github.com/idia-astro/fits2idia
   Copyright 2019, 2020, 2021 the Inter-University Institute for Data Intensive Astronomy (IDIA)
   SPDX-License-Identifier: GPL-3.0-or-later
*/

#ifndef __IMAGE_H
#define __IMAGE_H

#include "common.h"
#include "Stats.h"
#include "MipMap.h"
#include "Timer.h"
#include "Util.h"
#include "IOCost.h"

using ms_d = std::chrono::duration<double, std::milli>;

enum eSmartConverterType { eInvalidConverterType=-1, // returned by parse_smartconverter_type() for unknown -T names
                           eAutoSelectedSmartConverter=0, eSmartConverterSpatialParallel=1, eSmartConverterChannelParallel=2, eSmartMicroMemoryConverter=3, eSmartConverterChannelParallelTwoPass=4,
                           eFastMemoryLimitedConverter=7 };

// It is now memory and execution time:
struct MemoryUsage {
    MemoryUsage() : total(0), exec_time_sec(0) {}
    
    std::unordered_map<std::string, hsize_t> sizes;
    hsize_t total;
    std::string note;
    
    // execution time:
    double exec_time_sec;
};

class Converter {
public:
    Converter() {}
    Converter(std::string inputFileName, std::string outputFileName, bool progress, bool zMips);
    virtual ~Converter();
    
    
    // static factory function to get the required or automatically suggested converter object:
    // smarttype = -T (eAutoSelectedSmartConverter -> getOptimalConverter), n_io_blocks = -1 (automatic) or the fixed -B value
    static std::unique_ptr<Converter> getConverter(std::string inputFileName, std::string outputFileName, eSmartConverterType smarttype, bool progress, bool zMips, int memoryLimitInMb, bool auto_mode, int n_io_blocks, const std::string& systemName);
    static std::unique_ptr<Converter> getOptimalConverter(std::string inputFileName, std::string outputFileName, bool progress, bool zMips, int memoryLimitInMb, bool auto_mode, int n_io_blocks, const std::string& systemName);    
    
    void convert();
    MemoryUsage reportMemoryUsage();
    double reportExecTime();
    MemoryUsage reportMemoryAndExecTime();
    virtual MemoryUsage calculateMemoryUsage() = 0;
    
    // parse list of included and excluded datasets to be saved in the output file(s):
    void ParseExcludeIncludeOptions( std::string exclude_list, std::string include_list );

    // checks the order of STOKES and FREQUENCY axis an if it is STOKES,FREQ sets flat swapStokesFreqAxis to true:
    bool checkIfSwapAxisRequired();
    
    // reduce memory usage:
    virtual bool ReduceMemoryUsage( hsize_t memoryLimit, int max_iter=10 );
    // restores the full-speed tuning (threads, dividers) before a new n_io_blocks is tried in checkMemoryUsage;
    // can_reduce_io_blocks = true means halving n_io_blocks is still possible and should be preferred over
    // degrading the tuning below its minimum (e.g. min_mipmap_threads):
    virtual void resetMemoryTuning( bool can_reduce_io_blocks ) {}
    // description of the current tuning parameters (empty if the converter has none):
    virtual std::string memoryTuningInfo() { return ""; }
    // false if -a cannot reduce the memory of this converter (used to avoid suggesting -a):
    virtual bool autoModeCanReduceMemory() { return true; }
    // false if the converter ignores n_io_blocks (checkMemoryUsage then does not search for it):
    virtual bool usesIOBlocks() { return true; }
    // Memory range in which the converter's configuration depends on the limit (bytes).
    // Informational only, these are NOT limits (the memory limit is always -M / fits2idiarc / detected limit).
    // 0 = not reported (unknown): the field is then not written to the status file and scripts fall back
    // to their own range.
    //   minimumMemory()       : smallest limit (-M) the converter accepts
    //   maximumUsefulMemory() : peak memory of the unconstrained configuration; a larger limit changes nothing
    // Written to the status file as MIN_MEMORY_MB / MAX_USEFUL_MEMORY_MB, e.g. for memory sweeps in test scripts.
    virtual hsize_t minimumMemory() { return 0; }
    virtual hsize_t maximumUsefulMemory() { return 0; }
    // Compact description of everything the memory limit decides (block sizes, strips, dividers, threads),
    // valid after checkMemoryUsage(). Two runs with the same converter, input, options and CONFIG produce
    // the same output, so test scripts can skip re-checking them. Written to the status file as CONFIG.
    // Format: <TYPE>[:key=value,key=value...] without spaces.
    virtual std::string configSignature() {
        std::string sig = getConverterType();
        if (usesIOBlocks()) {
            sig += ":n_io_blocks=" + std::to_string(n_io_blocks);
        }
        return sig;
    }
    bool checkMemory(hsize_t memoryLimit, bool auto_mode );
    bool checkMemoryUsage( int n_io_blocks, hsize_t memoryLimit, bool auto_mode );
    
    // calculate IO cost :
    virtual IOCostBreakdown estimateIO(hsize_t stokes, hsize_t depth, hsize_t height, hsize_t width, hsize_t numBins, const IOCostModel& readModel, const IOCostModel& writeModel);
    
    void setIOBlocks( int _n_io_blocks ){ n_io_blocks = _n_io_blocks; }
    
    void setSystemName(const char* system_name );
    
    void getDimensions( hsize_t& _stokes, hsize_t& _depth, hsize_t& _height, hsize_t& _width );
    
    // functions about the type of the converter and its parameters to be used 
    // in saving metadata to the output HDF5 file:
    virtual const char* getConverterType() = 0;
    
public:
    static bool rotatedDatasetChunking;       // -C : allow chunking if it pays off
    static bool rotatedDatasetChunkingForce;  // optional: skip the write-side test (for retests)
    static hsize_t maxSwizzledChunkBytes;     // optional: -C cap, default 64 MB
    static std::vector<hsize_t> rotatedChunkOverride; // -K w,h[,d]: explicit chunk dims, overrides -F/-L sizing

    // 4-D {1, cw, ch, cd}, or {} = contiguous. Decided once, after n_io_blocks is final.
    const std::vector<hsize_t>& getSwizzledChunkDims();
protected:
    std::vector<hsize_t> chooseSwizzledChunkDims();
    std::vector<hsize_t> swizzledChunkDims4;
    bool swizzledChunkDimsChosen = false;    
    
    virtual void copyAndCalculate() = 0;
    
    void DebugDimsAndParameters( const std::vector<hsize_t>& swizzledDims, const std::vector<hsize_t>& swizzledChunkDims, const H5::DataSet& swizzledDataSet );
    
    Timer timer;
    bool progress;
    bool zMips;
    std::string systemName; // can help with predictions by using system-specific measured BWs etc
    
    std::string tempOutputFileName;
    std::string outputFileName;
    fitsfile* inputFilePtr;
    bool      swapStokesFreqAxis;
    
    // flags which Datasets to created in the output file(s):
    // empty set means - all the datasets are created
    // when the set is not empty then only the specified datasets will be saved:
    std::unordered_map<std::string, bool> output_datasets;
    bool includeDataset(const char* dataset);
    
    // Main HDF5 objects
    H5::H5File outputFile;
    H5::Group outputGroup;
    H5::DataSet standardDataSet;
    H5::DataSet swizzledDataSet;
    
    float* standardCube;
    float* rotatedCube;
    
    // Stats
    Stats statsXY;  // per channel stats and histogram
    Stats statsZ;
    Stats statsXYZ; // per cube histogram (using entire cube)
    
    // MipMaps
    MipMaps mipMaps;
    
    int N;
    hsize_t stokes, depth, height, width;
    hsize_t numBins;
    
    // optimisations :
//    hsize_t height_chunk; // block in height used for partial histograms calculations = height / height_divider
//    int height_divider; // this specify how to divide height for partial histograms OpenMP optimisation 
                        // this is required when too much memory is required without any division
    int n_io_blocks; // number of channel images read at once to optimise I/O to read larger portions of file
//    int min_mipmap_threads; // minimum number of MipMap threads in OMP version (otherwise = CONST = 1)

    int rotation_tile_size; // size of tile used in rotation pass reading from HDF5 file
        
    // Dataset dimensions    
    std::vector<hsize_t> standardDims;
    std::vector<hsize_t> swizzledDims;
    std::vector<hsize_t> tileDims;
    
    std::string swizzledName;
};


// Like FastConverter (whole Stokes cube in memory, one FITS read per Stokes), but the rotated dataset
// and the Z statistics are produced in spatial strips of stripWidth columns, so only one strip of the
// rotated cube (and of statsZ) is in memory at a time. stripWidth is derived from the memory limit;
// with no limit (or enough memory) stripWidth == width and it behaves exactly like FastConverter.
class FastConverterLimitedMemory : public Converter {
public:
    FastConverterLimitedMemory(std::string inputFileName, std::string outputFileName, bool progress, bool zMips);
    MemoryUsage calculateMemoryUsage() override;
    virtual bool ReduceMemoryUsage( hsize_t memoryLimit, int max_iter=10 ) override;

    void setMemoryLimit(int _memoryLimitInMb);
    hsize_t getStripWidth() const { return stripWidth; }
    hsize_t getMipChannelBlock() const { return mipChannelBlock; }

    virtual const char* getConverterType() override { return "FAST-LIMITED-MEMORY"; }
    // strip width / mipmap block are already fitted in setMemoryLimit() and the whole cube is always in memory:
    virtual bool autoModeCanReduceMemory() override { return false; }
    virtual bool usesIOBlocks() override { return false; }
    // smallest configuration (1-column strip, smallest mipmap block) / single strip and single mipmap block:
    virtual hsize_t minimumMemory() override { return peakMemory(1, minMipChannelBlock()); }
    virtual hsize_t maximumUsefulMemory() override { return peakMemory(width, depth); }
    virtual std::string configSignature() override {
        return std::string(getConverterType()) + ":strip_width=" + std::to_string(stripWidth)
               + ",mip_channel_block=" + std::to_string(mipChannelBlock);
    }

    virtual IOCostBreakdown estimateIO(hsize_t stokes, hsize_t depth, hsize_t height, hsize_t width, hsize_t numBins, const IOCostModel& readModel, const IOCostModel& writeModel) override;

protected:
    void copyAndCalculate() override;

    // memory model: peak = fixed + statsZ(sw) + max(strip(sw), mipmaps(cb))
    hsize_t fixedMemory();                  // cube + XY/XYZ stats
    hsize_t statsZGroupWidth(hsize_t sw);   // columns of Z stats buffered before one write (whole strips, >= statsZ chunk width)
    hsize_t statsZMemory(hsize_t sw);       // Z stats for one group of strips (kept for the whole run)
    hsize_t stripMemory(hsize_t sw);        // rotated strip (rotation phase only)
    hsize_t mipMemory(hsize_t cb);          // mipmap buffers for cb channels (mipmap phase only)
    hsize_t peakMemory(hsize_t sw, hsize_t cb);
    hsize_t minMipChannelBlock();           // depth with Z-mips, otherwise 1
    bool fitToMemory(hsize_t memoryLimit);  // sets stripWidth / mipChannelBlock, false if nothing fits

    int memoryLimitInMb;
    hsize_t stripWidth;      // number of image columns (x) per rotation strip
    hsize_t mipChannelBlock; // number of channels per mipmap block
};

class SmartConverter : public Converter {
public:
    SmartConverter(std::string inputFileName, std::string outputFileName, bool progress, bool zMips);
//    SmartConverter(std::string inputFileName, std::string outputFileName, bool progress, bool zMip);
    MemoryUsage calculateMemoryUsage() override;
    // virtual so that getConverter() (which holds a SmartConverter*) reaches overrides such as
    // MicroMemoryConverter::setMemoryLimit, which also sizes its buffers to the limit
    virtual void setMemoryLimit(int _memoryLimitInMb){ memoryLimitInMb = _memoryLimitInMb; }

    // functions about the type of the converter and its parameters to be used 
    // in saving metadata to the output HDF5 file:
    virtual const char* getConverterType() override { return "SMART-XY-PARALLEL"; }
    
    // reduce memory usage:
    // needs to be public to be used in a static function in Converter
    virtual bool ReduceMemoryUsage( hsize_t memoryLimit, int max_iter=10 );
    virtual void resetMemoryTuning( bool can_reduce_io_blocks ) override;
    virtual std::string memoryTuningInfo() override;
    virtual std::string configSignature() override {
        return Converter::configSignature() + ",height_divider=" + std::to_string(height_divider)
               + ",mipmap_threads=" + std::to_string(allowed_mipmaps_threads);
    }

    // calculate IO cost :
    virtual IOCostBreakdown estimateIO(hsize_t stokes, hsize_t depth, hsize_t height, hsize_t width, hsize_t numBins, const IOCostModel& readModel, const IOCostModel& writeModel);

protected:
    int memoryLimitInMb;
    int allowed_mipmaps_threads;
 
    void copyAndCalculate() override;
    
    // calculate rotated dataset:
    // Return value:
    //     execution time in milli-seconds
    // used to be double calculateRotatedData(double& total_io_ms)
    virtual double calculateRotatedDataAndCubeHistogram(double& total_io_ms,
                                                        const std::vector<double>& savedCubeMin,
                                                        const std::vector<double>& savedCubeMax);
    
    // optional second pass to calculate exect XYZ (cube) histogram:
    // double doSecondPass( unsigned int s, double& total_io_ms );
    
    // calculate Stats for channel (min/max etc):
    // Parameters:
    //     indexXY - channel (c)
    //     block_pos - position of the block to be processed
    //
    // Return value:
    //     execution time in milli-seconds
    // TODO : check if I can simplify these parameters a bit more 
    double calculateChannelStats( hsize_t indexXY, hsize_t block_pos );

    // calculate channel histograms
    // Parameters:
    //     indexXY - channel (c)
    //     block_pos - position of the block to be processed
    //
    // Return value:
    //     execution time in milli-seconds
    // TODO : check if I can simplify these parameters a bit more     
    double calculateChannelHistogram( hsize_t indexXY, hsize_t block_pos );
    
    // calculate rotated channel:
    // Return value:
    //     execution time in milli-seconds
    // TODO : check if I can simplify these parameters a bit more     
    double calculateRotatedChannel( unsigned int s, hsize_t c_start, hsize_t c_end, float* standardCube, float* rotatedCube, int sliceIncrement );
    
    void SetChunkDivider( int divider );
    
    
    void ReadRotateWriteFullDepth(float* standardSliceToRead, float* rotatedSliceToWrite, unsigned int s, hsize_t xStart, hsize_t yStart,
        hsize_t xLimit, hsize_t yLimit, hsize_t xIncrement, hsize_t yIncrement);
    void ReadRotateWritePartialDepth(float* standardSliceToRead, float* rotatedSliceToWrite, unsigned int s, hsize_t xStart, hsize_t yStart,
        hsize_t zStart, hsize_t xLimit, hsize_t yLimit, hsize_t zLimit, hsize_t xIncrement, hsize_t yIncrement, hsize_t zIncrement);
         
    // optimisations :
    hsize_t height_chunk; // block in height used for partial histograms calculations = height / height_divider
    int height_divider; // this specify how to divide height for partial histograms OpenMP optimisation 
                        // this is required when too much memory is required without any division
    int min_mipmap_threads; // minimum number of MipMap threads in OMP version (otherwise = CONST = 1)
    bool keep_min_mipmap_threads; // true -> ReduceMemoryUsage does not go below min_mipmap_threads (n_io_blocks is reduced first)

    // auxiliary objects used in calculations:
    std::vector<MipMaps> thread_mipmaps_array;
};

class SmartFastTwoPassConverter : public SmartConverter {
public:
    SmartFastTwoPassConverter(std::string inputFileName, std::string outputFileName, bool progress, bool zMips);
    MemoryUsage calculateMemoryUsage() override;
    virtual bool ReduceMemoryUsage( hsize_t memoryLimit, int max_iter=10 ) override;
    
    // functions about the type of the converter and its parameters to be used 
    // in saving metadata to the output HDF5 file:
    virtual const char* getConverterType() override { return "SMART-CHAN-PARALLEL-2PASS"; }
    
    virtual IOCostBreakdown estimateIO(hsize_t stokes, hsize_t depth, hsize_t height, hsize_t width, hsize_t numBins, const IOCostModel& readModel, const IOCostModel& writeModel) override;
    
protected:
    void copyAndCalculate() override;
    
};    



class MicroMemoryConverter : public SmartConverter {
public:
    MicroMemoryConverter(std::string inputFileName, std::string outputFileName, bool progress, bool zMips);
    MemoryUsage calculateMemoryUsage() override;
    virtual bool ReduceMemoryUsage(hsize_t memoryLimit, int max_iter) override;
    virtual IOCostBreakdown estimateIO(hsize_t stokes, hsize_t depth, hsize_t height, hsize_t width, hsize_t numBins, const IOCostModel& readModel, const IOCostModel& writeModel) override;

    virtual const char* getConverterType() override { return "MICRO-MEMORY"; }
    // I/O granularity is set by rows_per_block / rotation_tile_size instead:
    virtual bool usesIOBlocks() override { return false; }

    // Sizes rows_per_block and rotation_tile_size to the limit (0 = no limit -> whole channel, full tile).
    virtual void setMemoryLimit(int _memoryLimitInMb) override;
    hsize_t getRowsPerBlock() const { return rows_per_block; }
    virtual std::string configSignature() override {
        return std::string(getConverterType()) + ":rows_per_block=" + std::to_string(rows_per_block)
               + ",rotation_tile=" + std::to_string(rotation_tile_size);
    }

protected:
    void copyAndCalculate() override;

    // memory model: peak = fixed + max(pass-1 row block, rotation tile buffers)
    hsize_t fixedMemory();                       // mipmaps + XY/XYZ stats (alive for the whole run)
    hsize_t rowBlockMemory(hsize_t rows);        // pass-1 FITS/HDF5 row-block buffer
    hsize_t rotationMemory(hsize_t tile);        // standardSlice + rotatedSlice + tile-sized Z stats
    hsize_t chooseRowsPerBlock(hsize_t budget);  // largest chunk-aligned row count fitting in budget, 0 if none
    bool fitToMemory(hsize_t memoryLimit);       // sets rows_per_block / rotation_tile_size, false if nothing fits

    static constexpr int MIN_ROTATION_TILE = 32;     // below this the rotation-pass I/O granularity is hopeless
    hsize_t rows_per_block;                      // image rows read/written per pass-1 call (height = whole channel)
};


#endif
