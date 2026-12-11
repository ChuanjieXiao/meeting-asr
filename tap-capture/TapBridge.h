// TapBridge.h — plain-C surface used by Swift.
#import <Foundation/Foundation.h>
#import <CoreAudio/CoreAudio.h>
#import <CoreAudio/CATapDescription.h>
#import <CoreAudio/AudioHardwareTapping.h>
#include <stdint.h>

int tap_api_available(void);
OSStatus tap_create_global(int unmuted, AudioObjectID *outTapID);
OSStatus tap_destroy(AudioObjectID tapID);
uint32_t tap_read_format(AudioObjectID tapID, void *outASBD);
char *tap_copy_uid(AudioObjectID tapID);
OSStatus tap_create_aggregate(AudioObjectID tapID, AudioObjectID *outDevice);
