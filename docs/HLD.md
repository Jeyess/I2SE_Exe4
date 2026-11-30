Line™ Tracker - uses raw visual data to find out where the line is, and outputs the angle and distance of the car in comparison to the line™.


Calibrator - used to find the cars’ behavior profile and the average latency between the PC and the car.
Using the turning+power while looking for a high enough change in the picture to determine the rough latency


Car controller - uses the expected latency (prioritising the newest frame if expected latency was exceeded), and the other calibration results to control the car.

Track driver - Maps out the track and tracks where the car is on it.
If there is a complete track mapped out, it will attempt to follow the fastest line.
If there isn’t it will follow the line™ (or the best estimate of the future track)




Flow:
- Calibrator to Car controller (latency) and Track Driver (power and steer).
- Line™ Tracker to Track Driver (All).
- Track Driver to Car Controller (A Direction Vector).
- Car Controller to Car (power and steer).
- Car to Line™ Tracker (Raw visual data).
