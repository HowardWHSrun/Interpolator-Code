# SFMTA K Line Data Collection Notes 

2025-08-18

This data was collected by Giovanny Cruz on August 18th 2025 in San Francisco as directed by Temba Mateke. This data was collected to support the GTFS Interpolation Task being performed by Howard Wang (intern) and Temba Mateke.

## Collection Notes

* This data was collected along the full length of the SFMTA K Line starting from Embarcadero station outbound to Ocean Avenue/CCSF Pedestrian Bridge station and back to Embarcadero station

* Trip 1 - Outbound
  * Boarded train around 12:20 PM PT
  * The GPS data goes from 12:17 PM to 1:07 PM (50 minutes)
  * The Accel data goes from 12:42 PM to 1:04 PM (20 minutes)
  * At 12:47 PM Giovanny said "Having trouble with the acceleration app. Looks like I have to keep the screen on the whole time". For this reason it seems the acceleration data for the outbound trip is only partial.
  * Data was sent at 1:08 PM
* Trip 2 - Inbound 
  * Likely boarded train around 1:10 PM
  * GPS data goes from 1:11 PM to 1:49 PM (38 minutes)
  * Accel data goes from 1:12 PM to 1:46 PM (34 minutes)
  * Data was sent at 1:55 PM
* GPS data was collected with "GPS Logger" app in `.gpx` format
  * The GPX format is an XML format
  * Recorded on Android Tablet?
* Acceleration data was collected with "Physics Toolbox Sensor Suite" in `.csv` format
  * The Z axis is the direction of vehicle motion, Y axis vertical, and X axis side to side.
  * Recorded on Gio's phone?