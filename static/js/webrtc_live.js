"use strict";

window.Tx2WebRtcPlayer = class {
  constructor(video, onFrame) {
    this.video = video;
    this.onFrame = onFrame;
    this.peer = null;
    this.session = null;
    this.closed = false;
    this.frameCallback = null;
    this.stream = null;
  }

  async start() {
    if (!window.RTCPeerConnection || !this.video.requestVideoFrameCallback) return false;
    const config = await fetch("/api/live/webrtc/config", { cache: "no-store" }).then((r) => r.json());
    if (!config.enabled) return false;
    const peer = new RTCPeerConnection({ iceServers: [] });
    this.peer = peer;
    const transceiver = peer.addTransceiver("video", { direction: "recvonly" });
    const codecs = (RTCRtpReceiver.getCapabilities("video")?.codecs || []).filter(
      (codec) => codec.mimeType.toLowerCase() === "video/h264",
    );
    if (codecs.length && transceiver.setCodecPreferences) transceiver.setCodecPreferences(codecs);
    if ("jitterBufferTarget" in transceiver.receiver) transceiver.receiver.jitterBufferTarget = 0;
    peer.ontrack = (event) => {
      if (!this.closed) {
        this.stream = event.streams[0] || new MediaStream([event.track]);
        this.video.srcObject = this.stream;
      }
    };
    await peer.setLocalDescription(await peer.createOffer());
    if (peer.iceGatheringState !== "complete") {
      await new Promise((resolve, reject) => {
        const timer = setTimeout(() => reject(new Error("ICE gathering timed out")), 5000);
        peer.addEventListener("icegatheringstatechange", () => {
          if (peer.iceGatheringState === "complete") {
            clearTimeout(timer);
            resolve();
          }
        });
      });
    }
    if (this.closed) return false;
    const response = await fetch("/api/live/webrtc/offer", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ type: peer.localDescription.type, sdp: peer.localDescription.sdp }),
    });
    const answer = await response.json();
    if (!response.ok) throw new Error(answer.error || "WebRTC negotiation failed");
    this.session = answer.session_id;
    if (this.closed) {
      this.close();
      return false;
    }
    await peer.setRemoteDescription({ type: answer.type, sdp: answer.sdp });
    this.video.dataset.transport = "webrtc";
    const frame = (_now, metadata) => {
      if (this.closed) return;
      const capture = config.absolute_timestamps && Number.isFinite(metadata.captureTime)
        ? performance.timeOrigin + metadata.captureTime : null;
      this.onFrame(capture, metadata);
      this.frameCallback = this.video.requestVideoFrameCallback(frame);
    };
    this.frameCallback = this.video.requestVideoFrameCallback(frame);
    await this.video.play();
    return true;
  }

  close() {
    this.closed = true;
    if (this.frameCallback !== null) this.video.cancelVideoFrameCallback(this.frameCallback);
    if (this.peer) this.peer.close();
    this.peer = null;
    if (this.video.srcObject === this.stream) this.video.srcObject = null;
    this.stream = null;
    if (this.session) {
      navigator.sendBeacon(`/api/live/webrtc/sessions/${encodeURIComponent(this.session)}/close`);
      this.session = null;
    }
  }
};
