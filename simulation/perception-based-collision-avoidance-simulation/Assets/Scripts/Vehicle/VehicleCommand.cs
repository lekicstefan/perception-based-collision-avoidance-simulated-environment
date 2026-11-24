public struct StopMessage
{
    public uint objectId;
    public double stop;      // m, odometer reading the car must stand still before
}

public enum SignKind : byte { SpeedLimit = 1, Stop = 2 }

public struct SignMessage
{
    public uint signId;
    public SignKind kind;
    public double position;     // m, odometer reading of the rear axle where the speed must be reached / the car must stand still
    public float targetSpeed;   // m/s, 0 for a stop sign
    public float hold;          // s to stay stopped after standstill (stop sign only)
}

public struct VehicleCommand
{
    public double dataTimestamp;  // sim time of the capture the command is based on; a newer command replaces an older one
    public bool hasMessage;       // false: nothing threatens the car
    public StopMessage message;
    public bool hasSign;          // false: no sign to react to (a reaction that is already running goes on)
    public SignMessage sign;
}