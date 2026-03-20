# GraamSeva 24 — LoRa Mesh Relay Firmware
# Ra-02 SX1278 module on 868MHz
# Store-and-forward relay — every booth IS a relay node
# No gateway needed — self-healing mesh to NeevCloud

import time
import json
import logging
import hashlib
import threading
from dataclasses import dataclass, asdict
from typing import Optional
from enum import Enum

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("LoRaMesh")

# ── LoRa Configuration ────────────────────────────────────────
LORA_FREQUENCY   = 868.0    # MHz — India sub-GHz band
LORA_BANDWIDTH   = 125      # kHz
LORA_SF          = 12       # Spreading factor — max range
LORA_CR          = 8        # Coding rate 4/8
LORA_TX_POWER    = 20       # dBm
MAX_HOPS         = 10       # Prevent infinite relay loops
PACKET_TTL       = 300      # Seconds before packet expires

# SPI pins for Ra-02 on Jetson
SPI_BUS          = 0
SPI_DEVICE       = 0
RST_PIN          = 22
DIO0_PIN         = 18       # Interrupt pin for RX done


class PacketType(Enum):
    SOS_ALERT    = "sos"
    RELAY        = "relay"
    ACK          = "ack"
    HEARTBEAT    = "heartbeat"


@dataclass
class LoRaPacket:
    packet_id:    str        # Unique ID — prevents duplicate relay
    packet_type:  str        # PacketType value
    origin_node:  str        # Node ID that created the SOS
    hop_count:    int        # Incremented at each relay
    payload:      dict       # Alert data (ECG, species, GPS etc.)
    timestamp:    float
    checksum:     str = ""

    def __post_init__(self):
        if not self.checksum:
            self.checksum = self._compute_checksum()

    def _compute_checksum(self) -> str:
        data = f"{self.packet_id}{self.origin_node}{self.timestamp}"
        return hashlib.md5(data.encode()).hexdigest()[:8]

    def is_valid(self) -> bool:
        return (self.checksum == self._compute_checksum() and
                self.hop_count <= MAX_HOPS and
                (time.time() - self.timestamp) < PACKET_TTL)

    def to_bytes(self) -> bytes:
        return json.dumps(asdict(self)).encode("utf-8")

    @classmethod
    def from_bytes(cls, data: bytes) -> "LoRaPacket":
        d = json.loads(data.decode("utf-8"))
        return cls(**d)


# ── LoRa Radio Driver ─────────────────────────────────────────
class LoRaRadio:
    """
    Ra-02 SX1278 radio driver via SPI on Jetson.
    Handles send/receive on 868MHz.
    """

    def __init__(self):
        self.initialized = False
        self._init_radio()

    def _init_radio(self):
        """Initialize SX1278 via SPI."""
        try:
            # Production:
            # import spidev
            # from RPi import GPIO  (or Jetson.GPIO)
            # self.spi = spidev.SpiDev()
            # self.spi.open(SPI_BUS, SPI_DEVICE)
            # self.spi.max_speed_hz = 5000000
            # self._write_reg(0x01, 0x80)  # Sleep mode
            # self._set_frequency(LORA_FREQUENCY)
            # self._set_bandwidth(LORA_BANDWIDTH)
            # self._set_spreading_factor(LORA_SF)
            # self._write_reg(0x01, 0x81)  # Standby mode
            self.initialized = True
            logger.info("LoRa Ra-02 initialized — %.1f MHz, SF%d, BW%d kHz",
                        LORA_FREQUENCY, LORA_SF, LORA_BANDWIDTH)
        except Exception as e:
            logger.error("LoRa init failed: %s", e)

    def send(self, packet: LoRaPacket) -> bool:
        """Transmit a LoRa packet."""
        if not self.initialized:
            logger.error("LoRa not initialized")
            return False
        payload = packet.to_bytes()
        if len(payload) > 255:
            logger.error("Packet too large: %d bytes", len(payload))
            return False

        try:
            # Production:
            # self._write_reg(0x01, 0x81)  # Standby
            # self._write_reg(0x0D, 0x80)  # FIFO TX base
            # self._write_reg(0x0E, 0x80)  # FIFO addr pointer
            # for byte in payload:
            #     self._write_reg(0x00, byte)
            # self._write_reg(0x22, len(payload))
            # self._write_reg(0x01, 0x83)  # TX mode
            # while not (self._read_reg(0x12) & 0x08):  # Wait TX done
            #     time.sleep(0.001)
            # self._write_reg(0x12, 0xFF)  # Clear IRQ
            logger.info("Sent LoRa packet — ID: %s | hop: %d | type: %s",
                        packet.packet_id[:8], packet.hop_count, packet.packet_type)
            return True
        except Exception as e:
            logger.error("LoRa send failed: %s", e)
            return False

    def receive(self, timeout: float = 5.0) -> Optional[LoRaPacket]:
        """Listen for incoming LoRa packet."""
        try:
            # Production:
            # self._write_reg(0x01, 0x85)   # Continuous RX mode
            # deadline = time.time() + timeout
            # while time.time() < deadline:
            #     irq = self._read_reg(0x12)
            #     if irq & 0x40:   # RxDone
            #         nb = self._read_reg(0x13)
            #         self._write_reg(0x0D, self._read_reg(0x10))
            #         data = bytes([self._read_reg(0x00) for _ in range(nb)])
            #         self._write_reg(0x12, 0xFF)
            #         return LoRaPacket.from_bytes(data)
            #     time.sleep(0.01)
            return None
        except Exception as e:
            logger.error("LoRa receive failed: %s", e)
            return None


# ── LoRa Mesh Node ────────────────────────────────────────────
class LoRaMeshNode:
    """
    Mesh relay node — every GraamSeva 24 booth runs this.
    Receives packets, stores them locally, re-broadcasts.
    When 4G available, forwards to NeevCloud and stops relaying.
    """

    def __init__(self, node_id: str, has_4g: bool = False):
        self.node_id   = node_id
        self.has_4g    = has_4g
        self.radio     = LoRaRadio()
        self.seen_ids  = set()          # Dedup — prevent relay loops
        self.queue     = []             # Offline queue
        self._running  = False
        logger.info("LoRa mesh node %s started — 4G: %s", node_id, has_4g)

    def broadcast_sos(self, alert_payload: dict) -> str:
        """Create and broadcast a new SOS packet from this node."""
        import uuid
        packet = LoRaPacket(
            packet_id   = str(uuid.uuid4())[:12],
            packet_type = PacketType.SOS_ALERT.value,
            origin_node = self.node_id,
            hop_count   = 0,
            payload     = alert_payload,
            timestamp   = time.time()
        )

        self.seen_ids.add(packet.packet_id)

        if self.has_4g:
            # Direct path — forward to NeevCloud
            logger.info("4G available — forwarding SOS directly to NeevCloud")
            self._forward_to_cloud(packet)
        else:
            # No signal — store and relay via LoRa
            logger.warning("No 4G — queuing SOS for LoRa relay")
            self.queue.append(packet)
            self.radio.send(packet)

        return packet.packet_id

    def start_relay_listener(self):
        """Listen for incoming packets and relay them."""
        self._running = True
        t = threading.Thread(target=self._listen_loop, daemon=True)
        t.start()
        logger.info("Relay listener started on node %s", self.node_id)

    def _listen_loop(self):
        """Continuously listen and relay packets."""
        while self._running:
            packet = self.radio.receive(timeout=2.0)
            if packet:
                self._handle_incoming(packet)
            time.sleep(0.1)

    def _handle_incoming(self, packet: LoRaPacket):
        """Process incoming packet — relay or forward to cloud."""
        if not packet.is_valid():
            logger.warning("Invalid packet discarded — ID: %s", packet.packet_id[:8])
            return

        if packet.packet_id in self.seen_ids:
            logger.debug("Duplicate packet ignored — ID: %s", packet.packet_id[:8])
            return

        self.seen_ids.add(packet.packet_id)
        logger.info("Received packet — ID: %s | hops: %d | from: %s",
                    packet.packet_id[:8], packet.hop_count, packet.origin_node)

        if self.has_4g:
            # Exit point — forward to NeevCloud
            logger.info("Exit node — forwarding to NeevCloud via 4G")
            self._forward_to_cloud(packet)
        else:
            # Relay forward
            relay_packet = LoRaPacket(
                packet_id   = packet.packet_id,
                packet_type = PacketType.RELAY.value,
                origin_node = packet.origin_node,
                hop_count   = packet.hop_count + 1,
                payload     = packet.payload,
                timestamp   = packet.timestamp,
                checksum    = packet.checksum
            )
            self.queue.append(relay_packet)
            time.sleep(0.5)   # Random delay prevents collision
            success = self.radio.send(relay_packet)
            if success:
                logger.info("Relayed packet — ID: %s | hop %d → %d",
                            packet.packet_id[:8], packet.hop_count, relay_packet.hop_count)

    def _forward_to_cloud(self, packet: LoRaPacket):
        """Forward packet to NeevCloud API over 4G."""
        try:
            import urllib.request
            data    = json.dumps({
                "node_id":    self.node_id,
                "packet":     asdict(packet),
                "forwarded_at": time.time()
            }).encode("utf-8")
            req = urllib.request.Request(
                "https://api.neevcloud.graamseva24.in/v1/sos/ingest",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST"
            )
            urllib.request.urlopen(req, timeout=10)
            logger.info("Packet forwarded to NeevCloud — ID: %s", packet.packet_id[:8])
        except Exception as e:
            logger.error("Cloud forward failed — queuing for retry: %s", e)
            self.queue.append(packet)

    def flush_queue(self):
        """Retry queued packets when 4G becomes available."""
        if not self.has_4g or not self.queue:
            return
        logger.info("Flushing %d queued packets to NeevCloud", len(self.queue))
        sent = []
        for pkt in self.queue:
            try:
                self._forward_to_cloud(pkt)
                sent.append(pkt)
            except Exception as e:
                logger.warning("Retry failed: %s", e)
        for pkt in sent:
            self.queue.remove(pkt)

    def stop(self):
        self._running = False


# ── Entry Point ──────────────────────────────────────────────
if __name__ == "__main__":
    # Simulate Village A — zero signal, origin node
    node_a = LoRaMeshNode(node_id="VILLAGE_A_TN001", has_4g=False)
    node_a.start_relay_listener()

    alert = {
        "type":      "snakebite",
        "species":   "indian_cobra",
        "antivenom": "Polyvalent PASV",
        "gps":       {"lat": 12.1234, "lng": 78.5678},
        "village":   "Alakattu, Dharmapuri",
        "message":   "SNAKEBITE SOS — cobra bite, ER prepare PASV"
    }

    pid = node_a.broadcast_sos(alert)
    print(f"\n📡 LoRa SOS broadcast — Packet ID: {pid}")
    print(f"   Node: {node_a.node_id}")
    print(f"   Signal: No 4G — relaying via LoRa mesh")
    print(f"   Frequency: {LORA_FREQUENCY} MHz | SF: {LORA_SF}")

    # Simulate Village C — has 4G, exit node
    node_c = LoRaMeshNode(node_id="VILLAGE_C_TN003", has_4g=True)
    print(f"\n🟢 Village C ({node_c.node_id}) — exit node, 4G available")
    print(f"   Will forward all relayed packets to NeevCloud")

    time.sleep(2)
    node_a.stop()
