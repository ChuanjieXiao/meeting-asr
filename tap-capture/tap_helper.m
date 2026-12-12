// tap_helper.m — the only ObjC in the project; Swift calls plain C.
//
// NOTE: aggregate-device dictionaries must use real CFString objects created
// with CFStringCreateWithCString. Using the CFSTR() literal macros together
// with kCFTypeDictionaryValueCallBacks crashes inside objc_msgSend on this
// macOS build, because the callback tries to retain a non-CF-object literal.
#import "TapBridge.h"

int tap_api_available(void) {
    if (@available(macOS 14.2, *)) { return 1; }
    return 0;
}

OSStatus tap_create_global(int unmuted, AudioObjectID *outTapID) {
    if (@available(macOS 14.2, *)) {
        CATapDescription *desc = [[CATapDescription alloc] initStereoGlobalTapButExcludeProcesses:@[]];
        if (!desc) { return -4; }
        desc.name = @"meeting-asr-tap";
        desc.privateTap = YES;
        desc.muteBehavior = unmuted ? CATapUnmuted : CATapMuted;
        return AudioHardwareCreateProcessTap(desc, outTapID);
    }
    return -1;
}

OSStatus tap_destroy(AudioObjectID tapID) {
    if (@available(macOS 14.2, *)) {
        return AudioHardwareDestroyProcessTap(tapID);
    }
    return -1;
}

uint32_t tap_read_format(AudioObjectID tapID, void *outASBD) {
    AudioObjectPropertyAddress addr = {
        .mSelector = kAudioTapPropertyFormat,   // 'tfmt'
        .mScope = kAudioObjectPropertyScopeGlobal,
        .mElement = kAudioObjectPropertyElementMain
    };
    UInt32 size = sizeof(AudioStreamBasicDescription);
    OSStatus st = AudioObjectGetPropertyData(tapID, &addr, 0, NULL, &size, outASBD);
    return (st == noErr) ? size : 0;
}

static CFStringRef tap_copy_uid_cf(AudioObjectID tapID) {
    AudioObjectPropertyAddress addr = {
        .mSelector = kAudioTapPropertyUID,      // 'tuid'
        .mScope = kAudioObjectPropertyScopeGlobal,
        .mElement = kAudioObjectPropertyElementMain
    };
    CFStringRef uid = NULL;
    UInt32 sz = sizeof(CFStringRef);
    if (AudioObjectGetPropertyData(tapID, &addr, 0, NULL, &sz, &uid) != noErr) { return NULL; }
    return uid;
}

char *tap_copy_uid(AudioObjectID tapID) {
    CFStringRef uid = tap_copy_uid_cf(tapID);
    if (!uid) { return strdup(""); }
    CFIndex maxLen = CFStringGetMaximumSizeForEncoding(CFStringGetLength(uid), kCFStringEncodingUTF8) + 1;
    char *buf = calloc(1, (size_t)maxLen);
    if (buf) { CFStringGetCString(uid, buf, maxLen, kCFStringEncodingUTF8); }
    CFRelease(uid);
    return buf ? buf : strdup("");
}

OSStatus tap_create_aggregate(AudioObjectID tapID, AudioObjectID *outDevice) {
    CFAllocatorRef alloc = kCFAllocatorDefault;
    CFStringRef tapUID = tap_copy_uid_cf(tapID);
    if (!tapUID) { return -10; }

    // Tap entry: uid + drift. Without "drift" the tap is not scheduled.
    CFStringRef subKeyUID   = CFStringCreateWithCString(alloc, "uid", kCFStringEncodingUTF8);
    CFStringRef subKeyDrift = CFStringCreateWithCString(alloc, "drift", kCFStringEncodingUTF8);
    int one = 1;
    CFNumberRef driftNum = CFNumberCreate(alloc, kCFNumberIntType, &one);
    CFMutableDictionaryRef tapEntry = CFDictionaryCreateMutable(alloc, 0,
        &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    CFDictionarySetValue(tapEntry, subKeyUID, tapUID);
    CFDictionarySetValue(tapEntry, subKeyDrift, driftNum);

    CFStringRef keyName = CFStringCreateWithCString(alloc, kAudioAggregateDeviceNameKey, kCFStringEncodingUTF8);
    CFStringRef keyUID  = CFStringCreateWithCString(alloc, kAudioAggregateDeviceUIDKey, kCFStringEncodingUTF8);
    CFStringRef keyPriv = CFStringCreateWithCString(alloc, kAudioAggregateDeviceIsPrivateKey, kCFStringEncodingUTF8);
    CFStringRef keyTaps = CFStringCreateWithCString(alloc, kAudioAggregateDeviceTapListKey, kCFStringEncodingUTF8);
    CFStringRef keyAuto = CFStringCreateWithCString(alloc, "tapautostart", kCFStringEncodingUTF8);
    CFStringRef valName = CFStringCreateWithCString(alloc, "meeting-asr-aggregate", kCFStringEncodingUTF8);
    CFStringRef valUID  = CFStringCreateWithCString(alloc, "meeting-asr-aggregate-uid", kCFStringEncodingUTF8);

    CFMutableDictionaryRef agg = CFDictionaryCreateMutable(alloc, 0,
        &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    CFDictionarySetValue(agg, keyName, valName);
    CFDictionarySetValue(agg, keyUID, valUID);
    CFDictionarySetValue(agg, keyPriv, kCFBooleanTrue);
    // Must be 0: the IOProc we create below drives the tap manually.
    int zero = 0;
    CFNumberRef autoStart = CFNumberCreate(alloc, kCFNumberIntType, &zero);
    CFDictionarySetValue(agg, keyAuto, autoStart);

    CFMutableArrayRef taps = CFArrayCreateMutable(alloc, 1, &kCFTypeArrayCallBacks);
    CFArrayAppendValue(taps, tapEntry);
    CFDictionarySetValue(agg, keyTaps, taps);

    AudioObjectID deviceID = kAudioObjectUnknown;
    OSStatus st = AudioHardwareCreateAggregateDevice(agg, &deviceID);
    if (st == noErr) { *outDevice = deviceID; }

    CFRelease(agg);
    CFRelease(taps);
    CFRelease(autoStart);
    CFRelease(keyName); CFRelease(keyUID); CFRelease(keyPriv); CFRelease(keyTaps); CFRelease(keyAuto);
    CFRelease(valName); CFRelease(valUID);
    CFRelease(tapEntry); CFRelease(subKeyUID); CFRelease(subKeyDrift); CFRelease(driftNum);
    CFRelease(tapUID);
    return st;
}

// MARK: - Microphone input
//
// The audio tap captures SYSTEM audio only. To hear the local speaker as well,
// the default input device is read with a second IOProc and mixed as a second
// channel downstream.

OSStatus mic_default_device(AudioObjectID *outDevice) {
    AudioObjectPropertyAddress addr = {
        .mSelector = kAudioHardwarePropertyDefaultInputDevice,
        .mScope = kAudioObjectPropertyScopeGlobal,
        .mElement = kAudioObjectPropertyElementMain
    };
    UInt32 size = sizeof(AudioObjectID);
    AudioObjectID dev = kAudioObjectUnknown;
    OSStatus st = AudioObjectGetPropertyData(kAudioObjectSystemObject, &addr, 0, NULL, &size, &dev);
    if (st == noErr && dev != kAudioObjectUnknown) { *outDevice = dev; }
    return st;
}

uint32_t mic_read_format(AudioObjectID device, void *outASBD) {
    AudioObjectPropertyAddress addr = {
        .mSelector = kAudioDevicePropertyStreamFormat,
        .mScope = kAudioDevicePropertyScopeInput,
        .mElement = kAudioObjectPropertyElementMain
    };
    UInt32 size = sizeof(AudioStreamBasicDescription);
    OSStatus st = AudioObjectGetPropertyData(device, &addr, 0, NULL, &size, outASBD);
    return (st == noErr) ? size : 0;
}

OSStatus mic_create_ioproc(AudioObjectID device, void *refcon,
                           MicFrameHandler handler, void **outProcID) {
    AudioDeviceIOProcID procID = NULL;
    AudioDeviceIOBlock block = ^(const AudioTimeStamp *now,
                                 const AudioBufferList *inputData,
                                 const AudioTimeStamp *inputTime,
                                 AudioBufferList *outputData,
                                 const AudioTimeStamp *outputTime) {
        handler(refcon, inputData);
    };
    OSStatus st = AudioDeviceCreateIOProcIDWithBlock(&procID, device, NULL, block);
    if (st == noErr) { *outProcID = (void *)procID; }
    return st;
}

OSStatus mic_start(AudioObjectID device, void *procID) {
    return AudioDeviceStart(device, (AudioDeviceIOProcID)procID);
}

OSStatus mic_stop(AudioObjectID device, void *procID) {
    return AudioDeviceStop(device, (AudioDeviceIOProcID)procID);
}

OSStatus mic_destroy_ioproc(AudioObjectID device, void *procID) {
    return AudioDeviceDestroyIOProcID(device, (AudioDeviceIOProcID)procID);
}
