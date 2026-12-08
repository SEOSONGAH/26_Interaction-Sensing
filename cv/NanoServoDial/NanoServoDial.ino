// Arduino Nano servo driver for the Getting-in-Touch robot head (signal on D6).
// Same protocol as ArduinoServoDial.ino, plus speed and release commands.
//
// Serial 115200, one command per line:
//   1509     target pulse width in us (900-2100)
//   S10      speed: us moved every 20 ms (1-40). S3 = old behaviour (150 us/s), S10 = 500 us/s
//   OFF      detach (servo goes limp)
//   ?        report "POS <current> <target> <speed>"
//
// Motion eases in/out: it accelerates up to the speed and slows down near the target,
// which keeps a heavy head from jerking/overshooting.
#include <Servo.h>

const byte SERVO_PIN = 6;
Servo motor;
float current = 1509, velocity = 0;
int target = 1509, speed = 10;
unsigned long lastStep = 0;
char line[12];
byte len = 0;

void handle(const char *cmd) {
  if (cmd[0] == 'S' || cmd[0] == 's') {
    int s = atoi(cmd + 1);
    if (s >= 1 && s <= 40) speed = s;
  } else if (!strcmp(cmd, "OFF") || !strcmp(cmd, "off")) {
    motor.detach();
    velocity = 0;
  } else if (cmd[0] == '?') {
    // fallthrough to report below
  } else {
    int v = atoi(cmd);
    if (v >= 900 && v <= 2100) {
      target = v;
      if (!motor.attached()) {
        motor.writeMicroseconds((int)current);
        motor.attach(SERVO_PIN);
      }
    }
  }
  Serial.print("POS "); Serial.print((int)current);
  Serial.print(' '); Serial.print(target);
  Serial.print(' '); Serial.println(speed);
}

void setup() { Serial.begin(115200); }

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n') {
      line[len] = 0;
      if (len) handle(line);
      len = 0;
    } else if (c != '\r' && len < sizeof(line) - 1) {
      line[len++] = c;
    }
  }
  if (motor.attached() && millis() - lastStep >= 20) {
    lastStep = millis();
    float remaining = target - current;
    // accelerate by 1 us/step^2, cap at speed, and brake so we stop exactly on target
    float brake = sqrt(2.0 * fabs(remaining));
    float vmax = min((float)speed, brake);
    float want = remaining > 0 ? vmax : -vmax;
    velocity += constrain(want - velocity, -1.0, 1.0);
    if (fabs(remaining) < 1.0) { current = target; velocity = 0; }
    else current += velocity;
    motor.writeMicroseconds((int)(current + 0.5));
  }
}
