using System.Collections.Generic;
using UnityEngine;

// The car's reaction to road signs: its own slot next to the obstacle message of the CommandExecutor.
// Speed limit: brake with a constant deceleration so that the target speed is reached at the position, release when it is reached
// (nothing holds the speed afterwards, the driver is trusted). Stop sign: brake to standstill at the position, stay stopped for
// `hold` seconds counted from standstill, release. Every sign id is reacted to once; after that its messages are ignored.
public class SignReaction
{
    enum Phase { Idle, Braking, Holding }

    readonly HashSet<uint> finished = new HashSet<uint>();
    SignMessage msg;
    Phase phase = Phase.Idle;
    float brake;            // m/s^2, the constant deceleration worked out for the message
    float sinceStart;       // s since the reaction began
    float holdLeft;

    // vehicle properties, taken over with the latest message
    float actuationDelay, jerkLimit, maxBrake;

    public bool Active { get { return phase != Phase.Idle; } }
    public uint SignId { get { return msg.signId; } }
    public bool Holding { get { return phase == Phase.Holding; } }
    public float Brake { get { return phase == Phase.Idle ? 0f : brake; } }

    // A message for a finished sign is ignored; one for the running sign only changes the position when it moved noticeably
    // (the processor sends a refined position every frame); one for another sign replaces the running reaction.
    public void Offer(SignMessage m, float v, double odometer, float actuationDelay, float jerkLimit, float maxBrake)
    {
        if (finished.Contains(m.signId)) return;
        this.actuationDelay = actuationDelay; this.jerkLimit = jerkLimit; this.maxBrake = maxBrake;

        if (phase == Phase.Idle || m.signId != msg.signId)
        {
            msg = m;
            phase = Phase.Braking;
            sinceStart = 0f;
            holdLeft = m.hold;
            if (!Compute(v, odometer)) Finish();
        }
        else if (phase == Phase.Braking && System.Math.Abs(m.position - msg.position) > 0.5)
        {
            msg.position = m.position;
            if (!Compute(v, odometer)) Finish();
        }
    }

    // Called every physics step. Returns the deceleration (>= 0) this reaction asks for.
    public float Step(float v, float dt)
    {
        if (phase == Phase.Idle) return 0f;
        sinceStart += dt;
        if (phase == Phase.Braking)
        {
            if (msg.kind == SignKind.SpeedLimit)
            {
                // the car still slows down while the delay runs out and the braking ramps off: release that much early
                float coast = brake * actuationDelay + brake * brake / (2f * jerkLimit);
                if (v <= msg.targetSpeed + coast) { Finish(); return 0f; }
            }
            else if (v < 0.05f) phase = Phase.Holding;
        }
        if (phase == Phase.Holding)
        {
            holdLeft -= dt;
            if (holdLeft <= 0f) { Finish(); return 0f; }
        }
        return brake;
    }

    public float Remaining(double odometer) { return phase == Phase.Idle ? 0f : (float)(msg.position - odometer); }

    void Finish()
    {
        finished.Add(msg.signId);
        phase = Phase.Idle;
        brake = 0f;
    }

    // The constant deceleration that takes the car from v to the target speed at the position. Returns false when there is nothing to
    // brake for (a speed limit at or above the current speed).
    bool Compute(float v, double odometer)
    {
        float vt = msg.kind == SignKind.Stop ? 0f : msg.targetSpeed;
        if (msg.kind == SignKind.SpeedLimit && v <= vt) return false;
        float d = v * v - vt * vt;
        // the car keeps its speed until the actuation delay has passed, so that distance is not left for braking
        float delayLeft = Mathf.Max(0f, actuationDelay - sinceStart);
        float remaining = (float)(msg.position - odometer) - v * delayLeft;
        // the braking rises at the jerk limit: remaining = d / (2a) + v * a / (2 * jerk), solved for a
        float reach = remaining * remaining - d * v / jerkLimit;
        brake = remaining > 0f && reach >= 0f ? Mathf.Min(d / (remaining + Mathf.Sqrt(reach)), maxBrake) : maxBrake;
        return true;
    }
}