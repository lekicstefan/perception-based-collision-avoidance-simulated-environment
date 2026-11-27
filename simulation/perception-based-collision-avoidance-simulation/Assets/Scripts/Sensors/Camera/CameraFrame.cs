public class CameraFrame
{
    public long captureTicks;  // Stopwatch.GetTimestamp() just before the render (latency measurement)
    public double timestamp;   // simulation time of the capture step (s)
    public int frameId;
    public int width, height;
    public string format;      // "jpeg" or "raw"
    public byte[] data;        // JPEG file, or raw RGB (top row first, 3 bytes per pixel, sRGB)
    public long doneTicks;     // Stopwatch.GetTimestamp() when the worker thread finished the frame (diagnostic only, never serialized)
    public float renderMs, gpuMs, queueMs, convertMs, encodeMs;   // where the time went, see CameraSensor (diagnostic only, never serialized)
    public float latencyMs;    // SIMULATOR DIAGNOSTIC ONLY (wall-clock capture to delivery). Never serialized; the boundary test (4.9) fails if it appears in a message.
    public PoseState pose;     // ego state at the capture step
}