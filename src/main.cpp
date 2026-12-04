#include <experimental/filesystem>

#include "SpikeSorter/LiveSorter.h"
#include "SpikeSorter/ThresholdCrossing.h"
#include "Decoder/Decoder.h"
#include "Gui/Gui.h"

#include "Networking/inputParameters.h"
#include "Networking/NetworkHelpers.h"
#include "Networking/FragmentManager.h"

#include "SpikeSorter/dataSocket.h" // for decoder to access getStreamSampleCt()

#include "Helpers/RetrainSignal.h" //drift retrain

#include <npp.h> // to get the number of GPU devices
std::atomic<bool> g_retrainRequested{ false };

#include <algorithm>
#include <map>
#include <memory>
#include <sstream>

// LSS_VERSION comes from the VERSION file via LiveSpikeSorter.vcxproj.
#ifndef LSS_VERSION
#define LSS_VERSION dev
#endif
#define LSS_STR2(x) #x
#define LSS_STR(x) LSS_STR2(x)
// run_lss.py reads this marker straight from the .exe bytes to check that the
// exe matches the launcher, without starting it (the exe asks for elevation).
static const char kVersionMarker[] = "LSS_VERSION=" LSS_STR(LSS_VERSION);

//Check if we are not in the .exe folder. A bit ugly, but it works
void exeFolderSetup() {
	bool bInProjFile = false;
	auto fPath = std::experimental::filesystem::current_path();

	for (auto & p : std::experimental::filesystem::directory_iterator(fPath)) {
		std::string test = p.path().string();
		if (test.substr(test.size() - 3) == "src") {
			bInProjFile = true;
			break;
		}
	}

	if (bInProjFile != true) {
		std::experimental::filesystem::current_path(fPath.parent_path().parent_path());
	}
}

// Check if LSS fails on start
[[noreturn]] static void exitOnSorterStartFailure(const std::string& why) {
	const std::string msg = "The sorter could not start:\n\n" + why;
	std::cerr << msg << std::endl;
	MessageBoxA(NULL, msg.c_str(), "Live Spike Sorter", MB_OK | MB_ICONERROR);
	std::exit(1);
}

void runLSSParallel(sockaddr_in mainAddr, InputParameters params, DataSocket* sharedSocket) {
	std::unique_ptr<LiveSorter> oSpikeSorter;
	try {
		oSpikeSorter = std::make_unique<LiveSorter>(params, mainAddr, sharedSocket);
	}
	catch (const std::exception& e) {
		exitOnSorterStartFailure(std::string("GPU ") + std::to_string(params.uSelectedDevice) + ", " +
			params.sInputFolder + "\n" + e.what());
	}

	try {
		oSpikeSorter->runSpikeSorting();
	}
	catch (const std::exception& e) {
		std::cerr << "Exception caught: " << e.what() << std::endl;
	}
}

void runSorter(sockaddr_in mainAddr, InputParameters params, DataSocket** &mNC) { // TODO does InputParameters need serialization now?
	// Initialize and run sorter object

	if (params.iSorterType == 0) {
		int nGPUsDetected;
		cudaGetDeviceCount(&nGPUsDetected);
		
		if (nGPUsDetected == 0) {
			exitOnSorterStartFailure("No NVIDIA GPU detected.");
		}

		if (params.vSelectedDevices.size() == 0) {
			std::cout << "WARNING: No devices selected for Live Spike Sorter. Running on one GPU by default.\n";
			params.vSelectedDevices.push_back(0);
		}

		DataSocket* sharedSocket = nullptr;
		try {
			sharedSocket = new StreamDataSocket(params.sDataAccquisitionHost,
				params.uDataAccquisitionPort,
				params.iSubstream,
				params.iMaxScanWindow,
				params.iMinScanWindow,
				params.fImecSamplingRate,
				params.fNidqSamplingRate,
				params.iDownsampling
			);
		}
		catch (const std::exception& e) {
			exitOnSorterStartFailure("Could not connect to SpikeGLX at " + params.sDataAccquisitionHost + ":" +
				std::to_string(params.uDataAccquisitionPort) +
				".\nIs SpikeGLX running, with its Command Server enabled on this address and port?\n\n" + e.what());
		}

		// starts spikeglx
		sharedSocket->startRun();

		for (auto const& deviceIndex : params.vSelectedDevices) {
			InputParameters lssParams = params;
			lssParams.uSelectedDevice = deviceIndex;
			lssParams.sInputFolder = params.mapDeviceFilePaths[deviceIndex];
			lssParams.sLSSOutputFolder = params.mapLSSOutputFolders[deviceIndex];
			auto sub = params.mapDeviceSubstreams.find(deviceIndex);
			lssParams.iSubstream = (sub != params.mapDeviceSubstreams.end()) ? sub->second : params.iSubstream;
			std::cout << "GPU " << deviceIndex << " sorts imec" << lssParams.iSubstream << std::endl;
			std::cout << "Setting LSS output folder to " << params.mapLSSOutputFolders[deviceIndex];
			std::thread lssThread = std::thread(runLSSParallel, mainAddr, lssParams, sharedSocket);
			lssThread.detach();
		}
	}
	else if (params.iSorterType == 1) {
		ThresholdCrossing tCrossing(params, mainAddr, mNC);
		tCrossing.runThresholdCrossing();
	}
	else {
		std::cout << "Sorter type " << params.iSorterType << " not supported." << std::endl;
	}
	
	// TODO Exit protocol
}

void runDecoder(Sock &mainServer, std::vector<sockaddr_in> sorterImecAddrs, std::vector<sockaddr_in> sorterNidqAddrs, InputParameters params, DataSocket** mNC) {
	// Blocks until receive connect message from gui, accquiring its address
	std::cout << "Main: Waiting to receive GUI addr to send to decoder..." << std::endl;
	sockaddr_in guiAddr = recvConnectMsg(&mainServer, _GUI);
	std::cout << "Main: GUI address received!" << std::endl;

	// Start up Decoder
	Decoder decoder(sorterImecAddrs, sorterNidqAddrs, guiAddr, params, mNC);
}

static const char* legacySdmParamKey(const std::string& flag) {
	static const std::map<std::string, const char*> table = {
		{ "--sdm_trigger_z", "trigger_z" },           { "--sdm_baseline_min_seconds", "baseline_min_seconds" },
		{ "--sdm_mode", "mode" },                     { "--sdm_offset", "offset" },
		{ "--sdm_offset_fs_low", "fs_offset_low" },   { "--sdm_offset_fs_high", "fs_offset_high" },
		{ "--sdm_offset_rs_low", "rs_offset_low" },   { "--sdm_offset_rs_high", "rs_offset_high" },
		{ "--sdm_trigger_z_fs_low", "fs_z_low" },     { "--sdm_trigger_z_fs_high", "fs_z_high" },
		{ "--sdm_trigger_z_rs_low", "rs_z_low" },     { "--sdm_trigger_z_rs_high", "rs_z_high" },
		{ "--sdm_stats", "stats_path" },              { "--sdm_rs_fs", "rs_fs_path" },
		{ "--sdm_spikes_file", "spikes_file" },       { "--sdm_event_file", "event_file" },
		{ "--sdm_decoder_work_folder", "work_folder" }, { "--sdm_decoder_window_ms", "window_ms" },
	};
	auto it = table.find(flag);
	return it == table.end() ? nullptr : it->second;
}

InputParameters parseCmdArgs(int argc, char* argv[]) {
	InputParameters cmdLineParams;

	int numSorters = -1;

	// set command line arguments as default GUI params
	for (int i = 1; i < argc; ++i) {
		std::string arg = argv[i];

		if (arg == "--n_gpus") {
			if (i + 1 >= argc) {
				std::cout << "Must supply integer after --n_gpus" << std::endl;
				exit(EXIT_SUCCESS);
			}

			int nGPUsDetected;
			cudaGetDeviceCount(&nGPUsDetected);

			numSorters = min(std::stoi(argv[i + 1]), nGPUsDetected);
			for (int j = 0; j < numSorters; j++) {
				cmdLineParams.vSelectedDevices.push_back(j);
			}

			if (numSorters < std::stoi(argv[i + 1]))
				std::cout << "WARNING: Requested " << argv[i + 1] << " GPUs/sorters, however, only " << nGPUsDetected 
				<< " GPUs detected on machine. Proceeding with only the first " << nGPUsDetected << " sorters passed in for arguments." << std::endl;
		}
		else if (arg == "--sdm_ip") {
			if (i + 1 >= argc) {
				std::cout << "Must supply IP address after --sdm_ip" << std::endl;
				exit(EXIT_SUCCESS);
			}
			
			cmdLineParams.sdmIP = argv[i + 1];
			std::cout << "Passed in stimulus display machine IP: " << cmdLineParams.sdmIP << std::endl;
		}
		else if (arg == "--sdm_port") {
			if (i + 1 >= argc) {
				std::cout << "Must supply port number after --sdm_port" << std::endl;
				exit(EXIT_SUCCESS);
			}

			cmdLineParams.sdmPort = std::stoi(argv[i + 1]);
			std::cout << "Passed in stimulus display machine port: " << cmdLineParams.sdmPort << std::endl;
		}
		else if (arg == "--sdm_subset") {
			if (i + 1 >= argc) {
				std::cout << "Must supply comma-separated indices after --sdm_subset" << std::endl;
				exit(EXIT_SUCCESS);
			}

			cmdLineParams.vSdmActivitySubset.clear();
			std::stringstream ss(argv[i + 1]);
			std::string item;
			while (std::getline(ss, item, ',')) {
				if (item.empty())
					continue;
				cmdLineParams.vSdmActivitySubset.push_back(std::stol(item));
			}
		}
		else if (arg == "--sdm_trigger_bin_ms") {
			if (i + 1 >= argc) {
				std::cout << "Must supply int after --sdm_trigger_bin_ms" << std::endl;
				exit(EXIT_SUCCESS);
			}
			cmdLineParams.sdmTriggerBinMs = std::stoi(argv[i + 1]);
		}
		else if (arg == "--sdm_processor") {
			if (i + 1 >= argc) {
				std::cout << "Must supply a processor name (e.g. zscore) after --sdm_processor" << std::endl;
				exit(EXIT_SUCCESS);
			}
			cmdLineParams.sdmProcessorType = argv[i + 1];
			std::cout << "SDM processor type: " << cmdLineParams.sdmProcessorType << std::endl;
		}
		else if (arg == "--sdm_param") {
			int j = i + 1;
			for (; j < argc && std::string(argv[j]).rfind("--", 0) != 0; ++j) {
				const std::string kv = argv[j];
				const size_t eq = kv.find('=');
				if (eq == std::string::npos || eq == 0) {
					std::cout << "Ignoring malformed --sdm_param '" << kv << "' (expected key=value)" << std::endl;
					continue;
				}
				cmdLineParams.mapSdmParams[kv.substr(0, eq)] = kv.substr(eq + 1);
			}
			i = j - 1;
		}
		else if (legacySdmParamKey(arg) != nullptr) {
			if (i + 1 >= argc) {
				std::cout << "Must supply a value after " << arg << std::endl;
				exit(EXIT_SUCCESS);
			}
			cmdLineParams.mapSdmParams[legacySdmParamKey(arg)] = argv[i + 1];
		}
		else if (arg == "--sglx_host") {
			if (i + 1 >= argc) {
				std::cout << "Must supply IP address after --sglx_host" << std::endl;
				exit(EXIT_SUCCESS);
			}
			cmdLineParams.sDataAccquisitionHost = argv[i + 1];
		}
		else if (arg == "--sglx_port") {
			if (i + 1 >= argc) {
				std::cout << "Must supply port number after --sglx_port" << std::endl;
				exit(EXIT_SUCCESS);
			}
			cmdLineParams.uDataAccquisitionPort = static_cast<uint16>(std::stoi(argv[i + 1]));
		}
		else if (arg == "--spike_stream") {
			if (i + 1 >= argc) {
				std::cout << "Must supply host:port after --spike_stream" << std::endl;
				exit(EXIT_SUCCESS);
			}
			cmdLineParams.sSpikeStreamAddr = argv[i + 1];
		}
		else if (arg == "--max_lag_ms") {
			if (i + 1 >= argc) {
				std::cout << "Must supply a number of milliseconds after --max_lag_ms" << std::endl;
				exit(EXIT_SUCCESS);
			}
			cmdLineParams.iTimeBehind = std::stoi(argv[i + 1]);
		}
		else if (arg == "--small_skip") {
			cmdLineParams.bSmallskip = true;
		}
		else if (arg == "--no_input_gui") {
			cmdLineParams.bSkipInputGui = true;
		}
		else if (arg == "--drift_estimation") {
			cmdLineParams.bDriftEstimation = true;
		}
		else if (arg == "--drift_window_s") {
			if (i + 1 >= argc) {
				std::cout << "Must supply a number of seconds after --drift_window_s" << std::endl;
				exit(EXIT_SUCCESS);
			}
			cmdLineParams.fDriftWindowSeconds = static_cast<float>(std::stof(argv[i + 1]));
		}
		else if (arg == "--drift_max_shift_um") {
			if (i + 1 >= argc) {
				std::cout << "Must supply a shift in microns after --drift_max_shift_um" << std::endl;
				exit(EXIT_SUCCESS);
			}
			cmdLineParams.fDriftMaxShiftUm = static_cast<float>(std::stof(argv[i + 1]));
		}
		else if (arg == "--drift_retrain_threshold_um") {
			if (i + 1 >= argc) {
				std::cout << "Must supply a shift in microns after --drift_retrain_threshold_um" << std::endl;
				exit(EXIT_SUCCESS);
			}
			cmdLineParams.fDriftRetrainThresholdUm = static_cast<float>(std::stof(argv[i + 1]));
		}
	}
	
	// second pass through for args that depend on some other args
	for (int i = 0; i < argc; ++i) {
		std::string arg = argv[i];
		if (arg == "--lss_input") {
			if (i + 1 >= argc) {
				std::cout << "Must supply " << numSorters << " paths after --lss_input" << std::endl;
				exit(EXIT_SUCCESS);
			}

			for (int j = 0; j < cmdLineParams.vSelectedDevices.size(); j++) {
				if (i + j + 1 >= argc) {
					std::cout << "Not enough parameters provided for --lss_input compared to --n_gpus. Setting paths to empty strings." << std::endl;
					cmdLineParams.mapDeviceFilePaths[cmdLineParams.vSelectedDevices[j]] = "";
					continue;
				}

				std::string val = argv[i + j + 1];
				if (val.length() >= 2 && val.substr(0, 2) == "--") {
					std::cout << "Not enough parameters provided for --lss_input compared to --n_gpus. Setting paths to empty strings." << std::endl;
					cmdLineParams.mapDeviceFilePaths[cmdLineParams.vSelectedDevices[j]] = "";
					continue;
				}

				cmdLineParams.mapDeviceFilePaths[cmdLineParams.vSelectedDevices[j]] = argv[i + j + 1];
			}
		}
		else if (arg == "--decoder_input") {
			if (i + 1 >= argc) {
				std::cout << "Must supply " << numSorters << " paths after --decoder_input" << std::endl;
				exit(EXIT_SUCCESS);
			}

			for (int j = 0; j < cmdLineParams.vSelectedDevices.size(); j++) {
				if (i + j + 1 >= argc) {
					std::cout << "Not enough parameters provided for --decoder_input compared to --n_gpus. Setting paths to empty strings." << std::endl;
					cmdLineParams.mapDecoderInputFolders[cmdLineParams.vSelectedDevices[j]] = "";
					continue;
				}

				std::string val = argv[i + j + 1];
				if (val.length() >= 2 && val.substr(0, 2) == "--") {
					std::cout << "Not enough parameters provided for --decoder_input compared to --n_gpus. Setting paths to empty strings." << std::endl;
					cmdLineParams.mapDecoderInputFolders[cmdLineParams.vSelectedDevices[j]] = "";
					continue;
				}

				cmdLineParams.mapDecoderInputFolders[cmdLineParams.vSelectedDevices[j]] = argv[i + j + 1];
			}
		}
		else if (arg == "--spikes_output") {
			if (i + 1 >= argc) {
				std::cout << "Must supply " << numSorters << " paths after --spikes_output" << std::endl;
				exit(EXIT_SUCCESS);
			}

			for (int j = 0; j < cmdLineParams.vSelectedDevices.size(); j++) {
				if (i + j + 1 >= argc) {
					std::cout << "Not enough parameters provided for --spikes_output compared to --n_gpus. Setting paths to empty strings." << std::endl;
					cmdLineParams.mapSpikeFiles[cmdLineParams.vSelectedDevices[j]] = "";
					continue;
				}

				std::string val = argv[i + j + 1];
				if (val.length() >= 2 && val.substr(0, 2) == "--") {
					std::cout << "Not enough parameters provided for --spikes_output compared to --n_gpus. Setting paths to empty strings." << std::endl;
					cmdLineParams.mapSpikeFiles[cmdLineParams.vSelectedDevices[j]] = "";
					continue;
				}

				cmdLineParams.mapSpikeFiles[cmdLineParams.vSelectedDevices[j]] = argv[i + j + 1];
			}
		}
		else if (arg == "--substream") {
			for (int j = 0; j < cmdLineParams.vSelectedDevices.size(); j++) {
				std::string val = (i + j + 1 < argc) ? argv[i + j + 1] : "--";
				if (val.length() >= 2 && val.substr(0, 2) == "--") {
					std::cout << "Not enough values provided for --substream compared to --n_gpus. Remaining sorters read imec0." << std::endl;
					break;
				}
				cmdLineParams.mapDeviceSubstreams[cmdLineParams.vSelectedDevices[j]] = std::stoi(val);
			}
		}
		else if (arg == "--cuda_output_dir") {
			if (i + 1 >= argc) {
				std::cout << "Must supply " << numSorters << " paths after --cuda_output_dir" << std::endl;
				exit(EXIT_SUCCESS);
			}

			for (int j = 0; j < cmdLineParams.vSelectedDevices.size(); j++) {
				if (i + j + 1 >= argc) {
					std::cout << "Not enough parameters provided for --cuda_output_dir compared to --n_gpus. Setting paths to empty strings." << std::endl;
					cmdLineParams.mapLSSOutputFolders[cmdLineParams.vSelectedDevices[j]] = "";
					continue;
				}

				std::string val = argv[i + j + 1];
				if (val.length() >= 2 && val.substr(0, 2) == "--") {
					std::cout << "Not enough parameters provided for --cuda_output_dir compared to --n_gpus. Setting paths to empty strings." << std::endl;
					cmdLineParams.mapLSSOutputFolders[cmdLineParams.vSelectedDevices[j]] = "";
					continue;
				}

				cmdLineParams.mapLSSOutputFolders[cmdLineParams.vSelectedDevices[j]] = argv[i + j + 1];
			}
		}
	}
	return cmdLineParams;
}
// ------------------------------------------------------------------------------
//
// Name			: main()
//
// Description  : The entry point. Starts up the the spike sorter, the decoder, 
// and GUI and provides them with all of the inputs needed to start processing 
// and interacting with one another.
//
// ------------------------------------------------------------------------------
int main(int argc, char* argv[]) {
	if (argc > 1 && std::string(argv[1]) == "--version") {
		std::cout << (kVersionMarker + sizeof("LSS_VERSION=") - 1) << std::endl;
		return 0;
	}

	exeFolderSetup(); // TODO check if this is necessary

	// Parse command line arguments and then autopopulate the input GUI with them
	InputParameters cmdLineParams = parseCmdArgs(argc, argv);
	Gui gui(cmdLineParams);

	// Gather the final input arguments after the user is finished with the input GUI
	InputParameters params = gui.gatherInputParameters();

	// Ensure output directories exist
	namespace fs = std::experimental::filesystem;
	for (auto const& deviceIndex : params.vSelectedDevices) {
		auto ensureDir = [](const std::string& path) {
			if (!path.empty()) {
				fs::create_directories(fs::path(path));
			}
		};
		ensureDir(params.mapLSSOutputFolders[deviceIndex]);
		ensureDir(params.mapDecoderInputFolders[deviceIndex]);
	}

	// Start the main server and perform handshakes with spikesorter
	std::cout << "Starting Main Server." << std::endl;
	sockaddr_in mainAddr = getSetupAddr(_LOCAL_HOST, gui.getMasterPort());

	Sock mainServer(Sock::UDP);
	if (!mainServer.bind(gui.getMasterPort())) {
		// If crashing here, change the value for master port
		std::string err = mainServer.errorReason();
		fprintf(stderr, "Error binding: %s\n", err.c_str());
		return 1;
	}

	std::cout << "Main Server socket bound to port " << gui.getMasterPort()
		<< " and listening for clients." << std::endl;

	std::cout << "Main Server is expecting the spike sorter(s) to connect now." << std::endl;

	// Start up spikeSorter
	std::cout << "Starting up spikeSorter" << std::endl;
	DataSocket** mNC = new DataSocket*();
	std::thread sorterThread = std::thread(runSorter, mainAddr, params, std::ref(mNC));

	// Blocks until receive connect message from every spikesorter, accquiring their addresses
	std::vector<sockaddr_in> sorterImecAddrs;
	std::vector<sockaddr_in> sorterNidqAddrs;
	int numSorters = params.iSorterType == 0 ? params.vSelectedDevices.size() : 1;

	for (int i = 0; i < numSorters; i++) {
		sockaddr_in sorterImecAddr = recvConnectMsg(&mainServer, _SPIKE_SORTER_IMEC);
		sockaddr_in sorterNidqAddr = recvConnectMsg(&mainServer, _SPIKE_SORTER_NIDQ);
		std::cout << "Main Server received a spike sorter connection from " << inet_ntoa((sorterImecAddr).sin_addr) <<
			" port " << ntohs((sorterImecAddr).sin_port) << std::endl;
		sorterImecAddrs.push_back(sorterImecAddr);
		sorterNidqAddrs.push_back(sorterNidqAddr);
	}


	// Startup decoder
	std::vector<std::thread> decoderThreads;

	// one decoder per spike sorter, one spike sorter per spikeglx substream
	for (auto const& deviceIndex : params.vSelectedDevices) {
		InputParameters decoderParams = params;
		decoderParams.uSelectedDevice = deviceIndex;
		decoderParams.sInputFolder = params.mapDeviceFilePaths[deviceIndex];
		decoderParams.sSpikesFile = params.mapSpikeFiles[deviceIndex];
		decoderParams.sDecoderWorkFolder = params.mapDecoderInputFolders[deviceIndex];

		decoderThreads.push_back(std::thread(runDecoder, mainServer, sorterImecAddrs, sorterNidqAddrs, decoderParams, mNC));
	}

	// Start up GUI
	gui.plotOutputs(mainAddr, params.iMaxScanWindow, params.iAvgWindowTime);

	// Wait for all sorter thread to finish
	bool finishedMsg;
	mainServer.recvData(&finishedMsg, sizeof(bool));

	// Join all threads
	sorterThread.join();

	for (int i = 0; i < numSorters; i++) {
		decoderThreads[i].join();
	}
	
	return 0;
}