/* This file is part of the FITS to IDIA file format converter: https://github.com/idia-astro/fits2idia
   Copyright 2019, 2020, 2021 the Inter-University Institute for Data Intensive Astronomy (IDIA)
   SPDX-License-Identifier: GPL-3.0-or-later
*/

#include <getopt.h>
#include <regex>
#include <fstream>
#include <sstream>
#include "Converter.h"

// fraction of the memory limit detected from the system used when the limit is not specified:
static const double DETECTED_MEMORY_FRACTION = 0.9;

// gethostname:
#include <unistd.h>
#include <climits>   // HOST_NAME_MAX
#include <string>

// Maps a -T name to a converter type. Full names only: the old first-letter shortcuts were ambiguous
// once 'slow'/'fast' were added ("spatial" -> 's' -> SLOW, "frequency"/"fast-twopass" -> 'f' -> FAST).
// Unknown names return eInvalidConverterType so getOptions() can stop with an error instead of
// silently running a different converter.
eSmartConverterType parse_smartconverter_type(const char* smartconverter_type) {
   DEBUG(printf("DEBUG : parse_smartconverter_type(%s)\n",smartconverter_type););

   struct { const char* name; eSmartConverterType type; } names[] = {
      {"auto",              eAutoSelectedSmartConverter},
      {"spatial",           eSmartConverterSpatialParallel},
      {"channel",           eSmartConverterChannelParallelTwoPass},
      {"frequency",         eSmartConverterChannelParallelTwoPass},
      {"twopass",           eSmartConverterChannelParallelTwoPass},
      {"2pass",             eSmartConverterChannelParallelTwoPass},
      {"channel-twopass",   eSmartConverterChannelParallelTwoPass},
      {"frequency-twopass", eSmartConverterChannelParallelTwoPass},
      {"fast-twopass",      eSmartConverterChannelParallelTwoPass},
      {"micro",             eSmartMicroMemoryConverter},
      {"fast-limited",      eFastMemoryLimitedConverter},
      {"limited",           eFastMemoryLimitedConverter},
   };
   for (const auto& n : names) {
      if (strcasecmp(smartconverter_type, n.name) == 0) {
         return n.type;
      }
   }
   return eInvalidConverterType;
}

void getSystemName(std::string& systemName)
{
   // on HPC compute nodes hostname is a node name (e.g. nid002820 on Setonix) -> SLURM cluster name has priority:
   const char* slurmCluster = getenv("SLURM_CLUSTER_NAME");
   if (slurmCluster && slurmCluster[0] != '\0') {
      systemName = slurmCluster;
      std::cout << "INFO : system name = " << systemName << " (from SLURM_CLUSTER_NAME)" << std::endl;
      return;
   }

   // use system name from OS functions:
   char buf[HOST_NAME_MAX + 1] = {0};
   if (gethostname(buf, sizeof(buf)) != 0) {
      systemName  = "unknown-host";
   } else {
      systemName = buf;
   }
}

struct commandLineOptions 
{
   std::string inputFileName;
   std::string outputFileName;
   eSmartConverterType smartconverter_type{eAutoSelectedSmartConverter}; // -T, default auto
   bool ioBlocksSet{false}; // -B given explicitly -> fixed n_io_blocks (and with -T auto: no memory adjustment unless -a)
   int ioBlocksValue{1};
   bool progress;
   bool onlyReportMemory{false};
   bool onlyReportMemoryAndExectime{false};
   bool zMips{false};
   bool rotatedDatasetChunking{false};
   bool rotatedDatasetChunkingForced{false};   
   double maxSwizzledChunkMb{0}; // 0 = default
   std::string rotatedChunkDims; // -K w,h[,d], empty = automatic
   int memoryLimitInMb{0};
   bool auto_mode{false};
   int n_io_blocks{1};
   std::string exclude_list;
   std::string include_list;
   std::string systemName;
   std::string statusFileName; // empty = <output>.status, "-" = no status file
   bool ioProbe{false}; // -P : quick file-system probe, record only
};

bool getOptions(int argc, char** argv, commandLineOptions& cmdLineOptions) {
    extern int optind;
    extern int optopt;
    extern char *optarg;
    std::string converter_type="unknown";
    
    int opt;
    bool err(false);
    
    std::ostringstream usage;
    usage << "IDIA FITS to HDF5 converter version " << HDF5_CONVERTER_VERSION 
    << " using IDIA schema version " << SCHEMA_VERSION << std::endl
    << "Usage: fits2idia [-o output_filename] [-p] [-M mem_MB] [-T converter] [-a] [-R|-m] [-z] input_filename" << std::endl << std::endl
    << "Converter selection and memory:" << std::endl
    << "-T\tConverter algorithm [default: auto]:" << std::endl
    << "\t   auto         : fully automatic - picks the converter with the shortest predicted time which fits in the memory limit," << std::endl
    << "\t                  and fits it in memory (implies -a, unless -B is given)" << std::endl
    << "\t   twopass      : channel-parallel two-pass converter (aliases: channel, frequency, 2pass, channel-twopass, frequency-twopass, fast-twopass)" << std::endl
    << "\t   micro        : minimum-memory converter (row blocks)" << std::endl
    << "\t   fast-limited : keeps the cube in memory, rotates in strips of columns sized to the memory limit (alias: limited)" << std::endl
    << "\t   spatial      : pixel-parallel smart converter (deprecated: manual use only, not selected by auto)" << std::endl
    << "-M\tMemory limit in MB [default: memory_limit from /etc/fits2idiarc, otherwise 90% of the limit detected from the system (cgroup, SLURM, ulimit -v or MemAvailable)]" << std::endl
    << "-a\tAdjust the selected converter's parameters (block size -B, threads) to fit in the memory limit." << std::endl
    << "\tAlways on with -T auto (unless -B is given). Without -a an explicit -T converter runs with -B (default 1) and stops if it does not fit." << std::endl
    << "\tfast-limited and micro always size their buffers from the memory limit, with or without -a" << std::endl
    << "-B\tFixed number of channels (blocks) read in one read transaction, used by twopass and spatial (deprecated) [default: 1, or chosen automatically with -a]." << std::endl
    << "\tOverrides the automatic choice of -a whatever the order of the options; with -T auto it also switches the memory adjustment off unless -a is given" << std::endl
    << "-R\tReport predicted memory usage and execution time without performing the conversion" << std::endl
    << "-m\tReport predicted memory usage and exit without performing the conversion. This is for backward compatibility, use -R to also see predicted exection time." << std::endl
    << "-H\tSystem name which can be used to use system specific I/O measurements (e.g. -H setonix), possible values: setonix, setonix-ssd, laptop" << std::endl
    << "-P\tQuick I/O probe (~5-15 s) before the conversion: times a few writes in the output directory and reads of the input file," << std::endl
    << "\tand compares them with the -H curves (IO_PROBE lines and the .status file). Record only: does not change the predictions or the converter choice" << std::endl
    << std::endl
    << "Input / output:" << std::endl
    << "-o\tOutput filename [default: input filename with .hdf5 extension]" << std::endl
    << "-w\tStatus file with the result of the run (STATUS=OK, MEMORY_LIMIT, REPORT_ONLY, ERROR, or STARTED after a crash), '-' = none [default: output_filename.status]" << std::endl
    << "-z\tInclude axis 3 in mipmap calculation (not supported by all converters, e.g. twopass)" << std::endl
    << std::endl
    << "Rotated dataset chunking (not used by fast-limited):" << std::endl
    << "-C\tChunk the rotated dataset if it is worth doing so [default: " << cmdLineOptions.rotatedDatasetChunking << "]" << std::endl
    << "-F\tForce chunking the rotated dataset regardless if worth doing [default: " << cmdLineOptions.rotatedDatasetChunkingForced << "]" << std::endl
    << "-L\tMaximum chunk size of the rotated dataset in MB, used with -C/-F [default: " << Converter::maxSwizzledChunkBytes / 1e6 << " MB]" << std::endl
    << "-K\tExplicit chunk dims of the rotated dataset as w,h[,d] (d defaults to full depth), implies -C, overrides -F/-L. For experiments" << std::endl
    << std::endl
    << "Output messages:" << std::endl
    << "-p\tPrint progress output (by default the program is silent)" << std::endl
    << "-v\tIncrease verbosity, can be repeated (-v -v or -vv): 1 = memory estimate details, 2 = per-block/tile timings, 3 = debug [default: " << DEFAULT_VERBOSITY_LEVEL << "]" << std::endl
    << "-q\tSuppress all non-error output. Deprecated; this is now the default." << std::endl
    << std::endl
    << "Removed options (they now stop with an error, please review the options above):" << std::endl
    << "-s\tThe old SLOW converter is not available in this version, select the converter with -T" << std::endl
    << "-S\tEvery converter is now selected with -T (default: auto)" << std::endl
    << "-r\tUse -a" << std::endl
    << std::endl
    << "Additional options specifying parameters of the convertion (e.g. allow for approximations):" << std::endl
    << "-E\tExclude specific datasets which can be: r (rotated), s (standard), m (mipmaps), h (channel histograms), c (cube histogram)" << std::endl
    << "-I\tIxclude specific datasets which can be: r (rotated), s (standard), m (mipmaps), h (channel histograms), c (cube histogram)" << std::endl;
    
    usage << std::endl;
    usage << "Recommended usage (mem_MB = memory available in MB):" << std::endl
          << "   - fully automatic (picks the optimal converter and fits it in memory): fits2idia INPUT.fits -o OUTPUT.hdf5 -p -M mem_MB" << std::endl
          << "   - if the user knows which converter they want                      : fits2idia INPUT.fits -o OUTPUT.hdf5 -p -M mem_MB -T CONVERTER -a" << std::endl
          << "   - to obtain estimated memory requirements and execution time, add option: -R (or -m)" << std::endl;

    gVerbosityLevel = DEFAULT_VERBOSITY_LEVEL;
    while ((opt = getopt(argc, argv, ":o:apqmRCFzvPM:B:T:H:E:I:K:L:w:")) != -1) {
        switch (opt) {
            case 'v':
                gVerbosityLevel++;
                break;
            // case 'r':
            case 'a': // closest to '-r' so we may uncomment the previous line if we want back-ward compatibility
                cmdLineOptions.auto_mode = true; // n_io_blocks = -1 (automatic) is set after the option loop unless -B is given
                break;
            case 'B':
                if (optarg) {
                   cmdLineOptions.ioBlocksValue = atol(optarg);
                   cmdLineOptions.ioBlocksSet = true;
                   if (cmdLineOptions.ioBlocksValue < 1) {
                      std::cerr << "Invalid -B " << optarg << " : the number of channels per block must be >= 1 (omit -B to choose it automatically)" << std::endl;
                      err = true;
                   }
                }
                break;
            case 'C':
                cmdLineOptions.rotatedDatasetChunking = true;
                Converter::rotatedDatasetChunking = true;
                break;

            case 'F':
                cmdLineOptions.rotatedDatasetChunking = true;
                cmdLineOptions.rotatedDatasetChunkingForced = true;
                Converter::rotatedDatasetChunking = true;      // -F implies -C
                Converter::rotatedDatasetChunkingForce = true;
                break;

            case 'E':
                if (optarg) {
                   cmdLineOptions.exclude_list = optarg;
                }
                break;
            case 'H':
                if (optarg) {
                   cmdLineOptions.systemName = optarg;
                }
                break;
            case 'I':
                if (optarg) {
                   cmdLineOptions.include_list = optarg;
                }
                break;

            case 'K':
                if (optarg) {
                    std::vector<hsize_t> dims;
                    bool bad = false;
                    for (auto& tok : split(optarg, ',')) {
                        char* end = nullptr;
                        unsigned long long v = strtoull(tok.c_str(), &end, 10);
                        if (tok.empty() || *end != '\0' || v == 0) { bad = true; break; }
                        dims.push_back((hsize_t)v);
                    }
                    if (bad || dims.size() < 2 || dims.size() > 3) {
                        std::cerr << "-K expects w,h or w,h,d (all > 0), e.g. -K 64,64 or -K 64,64,3842" << std::endl;
                        err = true;
                    } else {
                        cmdLineOptions.rotatedChunkDims = optarg;
                        cmdLineOptions.rotatedDatasetChunking = true;
                        Converter::rotatedChunkOverride = dims;
                        Converter::rotatedDatasetChunking = true;   // -K implies -C
                    }
                }
                break;                
            case 'L':
                if (optarg) {
                    double mb = atof(optarg);
                    if (mb <= 0 || mb >= 4096) {   // HDF5 chunks must be < 4 GB
                        std::cerr << "-L expects a chunk size limit in MB, 0 < L < 4096" << std::endl;
                        err = true;
                    } else {
                        Converter::maxSwizzledChunkBytes = (hsize_t)(mb * 1e6);
                        cmdLineOptions.maxSwizzledChunkMb = mb;
                    }
                }
                break;
                                
            case 'o':
                cmdLineOptions.outputFileName.assign(optarg);
                break;
            case 'p':
                cmdLineOptions.progress = true;
                break;
            case 'P':
                cmdLineOptions.ioProbe = true;
                break;
            case 'q':
                std::cerr << "The -q flag is deprecated. The converter is quiet by default." << std::endl;
                break;
            case 'm':
                // only print memory usage and exit
                cmdLineOptions.onlyReportMemory = true;
                break;
            case 'R':
                // only print memory usage and exit
                cmdLineOptions.onlyReportMemoryAndExectime = true;
                break;
            case 'M':
                if (optarg) {
                    cmdLineOptions.memoryLimitInMb = atof(optarg);   
                }
                break;
            case 'T':
                if (optarg) {
                   converter_type = optarg;
                   cmdLineOptions.smartconverter_type = parse_smartconverter_type(converter_type.c_str());
                   DEBUG(printf("DEBUG : smartconverter_type = %d (%s)\n",(int)cmdLineOptions.smartconverter_type,converter_type.c_str()););
                   if (cmdLineOptions.smartconverter_type == eInvalidConverterType) {
                      std::cerr << "Unknown converter type '" << converter_type << "' for -T. Valid: auto, twopass (channel, frequency, 2pass), "
                                << "micro, fast-limited (limited), spatial (deprecated)." << std::endl;
                      err = true;
                   }
                   // NOTE: -a implied by -T auto is set after the option loop,
                   //       so that the result does not depend on the order of -T, -a and -B on the command line
                }
                break;
            case 'z':
                cmdLineOptions.zMips = true;
                break;
            case 'w':
                cmdLineOptions.statusFileName.assign(optarg);
                break;
            case ':':
                err = true;
                std::cerr << "Missing argument for option -" << (char)optopt << "." << std::endl;
                break;
            case '?':
                err = true;
                std::cerr << "Unknown option -" << (char)optopt << "." << std::endl;
                // options of the previous versions, removed so that users review their command lines:
                if (optopt == 's') {
                    std::cerr << "The -s option (old SLOW converter) was removed: this version selects the converter with -T (default: auto)." << std::endl;
                } else if (optopt == 'S') {
                    std::cerr << "The -S option was removed: every converter is now selected with -T (default: auto)." << std::endl;
                } else if (optopt == 'r') {
                    std::cerr << "The -r option was removed: use -a." << std::endl;
                }
                if (optopt == 's' || optopt == 'S' || optopt == 'r') {
                    std::cerr << "Please review the options below." << std::endl;
                }
                break;
        }
    }
    
    // Resolved after the option loop, so that the order of -T, -a and -B does not matter:
    //  - -T auto (the default) is fully automatic: pick the converter AND fit it in memory (= -a),
    //    unless -B fixes the block size (then no memory adjustment, unless -a is also given)
    //  - an explicit -B always wins over the automatic block size of -a
    if (cmdLineOptions.smartconverter_type == eAutoSelectedSmartConverter && !cmdLineOptions.ioBlocksSet) {
        cmdLineOptions.auto_mode = true;
    }
    if (cmdLineOptions.ioBlocksSet) {
        cmdLineOptions.n_io_blocks = cmdLineOptions.ioBlocksValue;
    } else if (cmdLineOptions.auto_mode) {
        cmdLineOptions.n_io_blocks = -1; // calculated automatically from the memory limit
    }

    if (strlen(cmdLineOptions.systemName.c_str()) <= 0 ) {
       getSystemName(cmdLineOptions.systemName);
    }
    
    if (optind >= argc) {
        err = true;
        std::cerr << "Missing input filename parameter." << std::endl;
    } else {
        cmdLineOptions.inputFileName.assign(argv[optind]);
        optind++;
    }
    
    if (argc > optind) {
        err = true;
        std::cerr << "Unexpected additional parameters." << std::endl;
    }
    
    if (cmdLineOptions.maxSwizzledChunkMb > 0) {
        if (!Converter::rotatedDatasetChunking) {
            std::cerr << "WARNING: -L has no effect without -C or -F" << std::endl;
        } else if (!Converter::rotatedChunkOverride.empty()) {
            std::cerr << "WARNING: -L is ignored when explicit chunk dims are given with -K" << std::endl;
        }
    }
            
    if (err) {
        std::cerr << std::endl << usage.str() << std::endl;
        return false;
    }
    
    if (cmdLineOptions.outputFileName.empty()) {
        auto fitsIndex = cmdLineOptions.inputFileName.find_last_of(".fits");
        if (fitsIndex != std::string::npos) {
            cmdLineOptions.outputFileName = cmdLineOptions.inputFileName.substr(0, fitsIndex - 4);
            cmdLineOptions.outputFileName += ".hdf5";
        } else {
            cmdLineOptions.outputFileName = cmdLineOptions.inputFileName + ".hdf5";
        }
    }

    if (cmdLineOptions.statusFileName.empty()) {
        cmdLineOptions.statusFileName = cmdLineOptions.outputFileName + ".status";
    } else if (cmdLineOptions.statusFileName == "-") {
        cmdLineOptions.statusFileName.clear();
    }

    return true;
}

void printOptions()
{
   std::cout << "##########################################" << std::endl;
   std::cout << "PARAMETERS:" << std::endl;
   std::cout << "Approximations:" << std::endl;
   std::cout << "\tChunk rotated dataset if it is worth : " << Converter::rotatedDatasetChunking << std::endl;
   std::cout << "\tForce chunking rotated dataset       : " << Converter::rotatedDatasetChunkingForce << std::endl;
   std::cout << "\tMax rotated chunk size               : " << Converter::maxSwizzledChunkBytes / 1e6 << " MB" << std::endl;
   std::cout << "\tExplicit rotated chunk dims (-K)     : ";
   if (Converter::rotatedChunkOverride.empty()) std::cout << "automatic"; else std::cout << Converter::rotatedChunkOverride;
   std::cout << std::endl;
   std::cout << "##########################################" << std::endl;
}

int main(int argc, char** argv) {
    commandLineOptions cmdLineOptions;    
    
    if (!getOptions(argc, argv, cmdLineOptions)) {
        return 1;
    }
    
    printOptions();

    // STATUS=STARTED now; the final status is written when main() returns (ERROR unless set below)
    StatusFile status(cmdLineOptions.statusFileName);
    status.add("INPUT", cmdLineOptions.inputFileName);
    status.add("OUTPUT", cmdLineOptions.outputFileName);

    hsize_t memoryLimit(0);
    bool memoryLimitInRcFile(false); // memory_limit = 0 in the file explicitly means no limit
    std::ifstream rcFile("/etc/fits2idiarc");
    if (rcFile.fail()){
        DEBUG(std::cout << "No system configuration file found." << std::endl;);
    } else {
        std::string line;
        while (std::getline(rcFile, line)){
            if (std::regex_match(line, std::regex("#.*"))) {
                continue;
            }
            std::smatch match;
            if (std::regex_match(line, match, std::regex(" *memory_limit *= *(\\d+) *"))) {
                std::stringstream sstream(match[1]);
                sstream >> memoryLimit;
                memoryLimitInRcFile = true;
            }
        }
    }

    // memory limit priority: -M, /etc/fits2idiarc, limit detected from the system (safety net for a forgotten -M)
    std::string detectedSource;
    const hsize_t detectedLimit = detectMemoryLimit(detectedSource);
    const bool onlyReport = cmdLineOptions.onlyReportMemory || cmdLineOptions.onlyReportMemoryAndExectime;
    if (cmdLineOptions.memoryLimitInMb > 0) {
       memoryLimit = cmdLineOptions.memoryLimitInMb * 1e6; // converting from MB to bytes
    } else if (memoryLimitInRcFile) {
       // getConverter() and the converters use the limit in MB:
       cmdLineOptions.memoryLimitInMb = std::min(memoryLimit / (hsize_t)1000000, (hsize_t)INT_MAX);
       std::cout << "INFO : memory limit = " << memoryLimit * 1e-9 << " GB from /etc/fits2idiarc" << std::endl;
    } else if (onlyReport) {
       // the report tells what a job would need, possibly from a login node -> its free memory must not change the answer
       if (detectedLimit > 0) {
          std::cout << "INFO : memory limit " << detectedLimit * 1e-9 << " GB detected from " << detectedSource << " is not applied in report mode (use -M to apply a limit)" << std::endl;
       }
    } else if (detectedLimit > 0) {
       // the memory estimates do not include HDF5 / CFITSIO overheads
       cmdLineOptions.memoryLimitInMb = std::min((hsize_t)(detectedLimit * DETECTED_MEMORY_FRACTION / 1e6), (hsize_t)INT_MAX);
       memoryLimit = cmdLineOptions.memoryLimitInMb * 1e6;
       std::cout << "INFO : no -M -> memory limit = " << memoryLimit * 1e-9 << " GB (" << int(DETECTED_MEMORY_FRACTION * 100 + 0.5) << "% of "
                 << detectedLimit * 1e-9 << " GB from " << detectedSource << ")" << std::endl;
    } else {
       std::cout << "WARNING : no memory limit specified (-M) or detected -> running without a memory limit" << std::endl;
    }
    if (!onlyReport && detectedLimit > 0 && memoryLimit > detectedLimit) {
       std::cout << "WARNING : memory limit of " << memoryLimit * 1e-9 << " GB exceeds the detected limit of " << detectedLimit * 1e-9
                 << " GB (" << detectedSource << ") -> the job may be killed when it runs out of memory" << std::endl;
    }

    status.add("MEMORY_LIMIT_MB", std::to_string(cmdLineOptions.memoryLimitInMb)); // 0 = no limit

    std::unique_ptr<Converter> converter;

    try {
        converter = Converter::getConverter(cmdLineOptions.inputFileName, cmdLineOptions.outputFileName, 
                                            cmdLineOptions.smartconverter_type, cmdLineOptions.progress, 
                                            cmdLineOptions.zMips, cmdLineOptions.memoryLimitInMb, cmdLineOptions.auto_mode,
                                            cmdLineOptions.n_io_blocks, cmdLineOptions.systemName);
        
        if (strlen(cmdLineOptions.systemName.c_str())>0) {
           converter->setSystemName(cmdLineOptions.systemName.c_str());
        }
        
        if (cmdLineOptions.n_io_blocks>1) {
           if (converter->usesIOBlocks()) {
              converter->setIOBlocks(cmdLineOptions.n_io_blocks);
           } else {
              std::cout << "WARNING : option -B " << cmdLineOptions.n_io_blocks << " is ignored by converter " << converter->getConverterType() << std::endl;
           }
        }
        
        // needs to be before memory and I/O and compute cost report 
        // as this function also selects the most optimal algorithm
        // so the report is based on what is decided here:
        bool memoryOk = converter->checkMemoryUsage(cmdLineOptions.n_io_blocks, memoryLimit, cmdLineOptions.auto_mode);
        status.add("CONVERTER", converter->getConverterType());
        status.add("CONFIG", converter->configSignature()); // what the memory limit decided, for test scripts
        // memory range for scripts (rounded up, so that -M <value> is accepted / reaches the full configuration):
        auto toMbCeil = [](hsize_t bytes) { return std::to_string((bytes + 999999) / 1000000); };
        if (converter->minimumMemory() > 0) {
            status.add("MIN_MEMORY_MB", toMbCeil(converter->minimumMemory()));
        }
        if (converter->maximumUsefulMemory() > 0) {
            status.add("MAX_USEFUL_MEMORY_MB", toMbCeil(converter->maximumUsefulMemory()));
        }
        if( !memoryOk ) {
            if (!cmdLineOptions.onlyReportMemoryAndExectime && !cmdLineOptions.onlyReportMemory) {
               // only exit in the full execution mode, not in report-only mode
               status.add("PREDICTED_MEMORY_MB", std::to_string(converter->calculateMemoryUsage().total / 1000000));
               status.set("MEMORY_LIMIT", "predicted memory exceeds the memory limit of " + std::to_string(cmdLineOptions.memoryLimitInMb) + " MB");
               return 1;
            }
        }

        // quick file-system probe, record only (does not change the predictions or the choice made above)
        if (cmdLineOptions.ioProbe) {
            for (const auto& r : runIOProbe(cmdLineOptions.outputFileName, cmdLineOptions.inputFileName, cmdLineOptions.systemName.c_str())) {
                std::string key = "IO_PROBE_" + r.name;
                std::transform(key.begin(), key.end(), key.begin(), ::toupper);
                std::ostringstream mbs, fac;
                mbs << r.mbPerSec; fac << r.factor;
                status.add(key + "_MBS", mbs.str());
                status.add(key + "_FACTOR", fac.str());
            }
        }

        // always print the memory and exec time report before starting processing
        // just to show the initial estimates for comparison with the actual results
        converter->reportMemoryAndExecTime();
        
        if (cmdLineOptions.onlyReportMemoryAndExectime) {
            status.set("REPORT_ONLY");
            return 0;
        } else {
            if (cmdLineOptions.onlyReportMemory) {
                converter->reportMemoryUsage();
                status.set("REPORT_ONLY");
                return 0;
            }
        }
                
        DEBUG(std::cout << "Converting FITS file " << cmdLineOptions.inputFileName << " to HDF5 file " << cmdLineOptions.outputFileName << std::endl;);

        converter->convert();
    } catch (const char* msg) {
        std::cerr << "Error: " << msg << ". Aborting." << std::endl;
        status.set("ERROR", msg);
        return 1;
    }

    status.set("OK");
    return 0;
}

