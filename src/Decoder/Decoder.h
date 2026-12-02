#ifndef DECODER_H_
#define DECODER_H_

#include <mutex>
#include <vector>
#include <memory>
#include <thread>
#include "SdmProcessor.h"
#include "../Networking/Sock.h"
#include "../Networking/sorterParameters.h"
#include "../Networking/spikesPayload.h"
#include "../Networking/inputParameters.h"
#include "../SpikeSorter/dataSocket.h"

class Decoder {
public:
	Decoder(
		std::vector<sockaddr_in> sorterImecAddrs, 
		std::vector<sockaddr_in> sorterNidqAddrs, 
		sockaddr_in guiAddr, 
		InputParameters params, 
		DataSocket** mNC);

	~Decoder();

private:
	// Thread functions
	std::thread eventReceiverThread;
	void spikeReceiver();

	// Variables for GUI
	sockaddr_in guiAddr;

	int16_t guiLabel; // guiLabel and eventLabel are different variables so reading in new eventStreamSampleCt doesn't change the true label on GUI
	long guiEventStreamSampleCt; // Same with eventStreamSampleCt
	int16_t nTrials;

	long streamSampleCt;
	long recordingOffset;


	// Socket for communication with sorter and GUI
	sockaddr_in sorterNidqAddr;

	Sock m_imecSock; 
	Sock m_nidqSock;
	std::unique_ptr<Sock> m_sdmSock; // connected to SDM; TCP/UDP chosen by the processor
	FragmentManager imecFm;
	FragmentManager nidqFm;

	std::vector<long> m_sdmActivitySubset;
	std::unique_ptr<SdmProcessor> m_sdmProcessor;
	int m_sdmTriggerBinMs;
	float m_sdmSamplingRateHz;

	bool readFromFile;
};

#endif /* DECODER_H_ */
