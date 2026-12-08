# Sample recordings (dummy data)

Realistic dummy logs in the current firmware's format, as saved from the phone's Bluetooth serial
terminal: one reading every ~3 s, about 3 minutes of walking. Use them to try the dashboard
(**Initiate Assessment → upload left + right**) or the admin page.

| File | Shoe | Contents |
|---|---|---|
| `left_walking_normal.txt` | left | FSR 1-4 only (the left shoe has no other sensors) |
| `right_walking_normal.txt` | right | FSR 1-4, shoe/skin/IR temperature, humidity, motion, steps |
| `left_forefoot_hotspot.txt` | left | very high forefoot (metatarsal / toe) pressure |
| `right_hot_humid.txt` | right | warm skin (34.5 °C), 82 % humidity, high heel load |
| `right_walking_normal_export.csv` | right | same as `right_walking_normal.txt`, as a CSV export (quoted columns, CRLF) |

FSR values are raw ADC in the range of the shoe's 16-bit ADS1115 (0 to about 26400, in steps of 16 like the
real board). They are synthetic and not from a real patient.
