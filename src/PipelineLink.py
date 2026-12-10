# PipelineLink 
# This class simply extends AudioCallback to allow the registration of a further callback in the chain. 
# A PipelineLink instance can therefore both recieve and transmit AudioPackets

from contextlib import nullcontext
from abc import abstractmethod
from src.ProcessingIdentity import canonical_json, identity


from src.AudioCallback import AudioCallback

class PipelineLink(AudioCallback):
    """Base class for pipeline links that can both receive and forward audio.

    Extends AudioCallback and provides registration for a downstream callback
    as well as recursive graph inspection. Factory-built embedding creators
    override the configuration with the portable processing signature.
    """
    INCLUDE_IN_PIPELINE_CONFIG = True
    CONFIG_VERSION = 1  
    def __init__(self):
        self.callback = None	
        self.previous = None
        self.timings = None  # Optional, runtime-only preparation telemetry.
        
    def measure_stage(self, name):
        return self.timings.measure(name) if self.timings is not None else nullcontext()

    def register_callback(
        self,
        callback,
    ):
        self.callback = callback

        if isinstance(callback, PipelineLink):
            callback.previous = self

    #default implementation 
    def next_audio(self, packet):
        """Default forwarder implementation that passes packet to the registered callback.

        Args:
            packet: AudioPacket or AudioBuffer to forward.
        """
        if self.callback is None:
            return
        else:
            self.callback.next_audio(packet)

    @abstractmethod
    def configuration_parameters(self) -> dict[str, any]:
        """Return parameters that affect this link's output.

        This is an abstract method implemented by subclasses.

        Returns:
            dict: Parameter mapping used for configuration serialization.
        """
        raise NotImplementedError 
        
    def configuration(self) -> dict[str, any]:
        """Return the serialized configuration dict for this link.

        The dict includes link_type, version, and parameters.
        """
        return {
            "link_type": type(self).__name__,
            "version": self.CONFIG_VERSION,
            "parameters": self.configuration_parameters(),
        }

    def configuration_json(self) -> str:
        """Return the JSON string of this link's configuration.

        The JSON is stable (sorted keys, compact separators).
        """
        return canonical_json(self.configuration())

    def configuration_hash(self) -> str:
        """Return SHA256 hash of this link's configuration JSON.

        Useful to identify link versions deterministically.
        """
        return identity(self.configuration())
        
    def get_config_links(self):
        """Collect configuration dicts for this link and its upstream chain.

        Walks previous links recursively and includes only those with
        INCLUDE_IN_PIPELINE_CONFIG set to True.
        """
        if self.previous is None:
            links = []
        else:
            links = list(
                self.previous.get_config_links()
            )

        if self.INCLUDE_IN_PIPELINE_CONFIG:
            links.append(
                self.configuration()
            )

        return links
    
    def get_config(self):
        if not self.INCLUDE_IN_PIPELINE_CONFIG and self.previous is not None:
            return self.previous.get_config()
        return {
            "schema_version": 1,
            "links": self.get_config_links(),
        }
        
    def get_config_json(self):
        return canonical_json(self.get_config())
    
    def get_config_hash(self):
        if not self.INCLUDE_IN_PIPELINE_CONFIG and self.previous is not None:
            return self.previous.get_config_hash()
        return identity(self.get_config())

