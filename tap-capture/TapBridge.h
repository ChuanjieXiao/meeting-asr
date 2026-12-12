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

// Microphone input ---------------------------------------------------------
// The tap carries system audio only. Reading the default INPUT device adds the
// local speaker as a second channel.
//
// Swift closures are not ObjC blocks: passing one across the C boundary and
// letting CoreAudio _Block_copy it crashed with SIGBUS inside Block_copy. The
// block is therefore created inside tap_helper.m; Swift supplies only a plain
// C function pointer plus an opaque context.
typedef void (*MicFrameHandler)(void *refcon, const AudioBufferList *inputData);

OSStatus mic_default_device(AudioObjectID *outDevice);
uint32_t mic_read_format(AudioObjectID device, void *outASBD);
OSStatus mic_create_ioproc(AudioObjectID device, void *refcon,
                           MicFrameHandler handler, void **outProcID);
OSStatus mic_start(AudioObjectID device, void *procID);
OSStatus mic_stop(AudioObjectID device, void *procID);
OSStatus mic_destroy_ioproc(AudioObjectID device, void *procID);
