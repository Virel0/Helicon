// Links the XCFramework as an app does and calls it, to show the module, the symbols and the
// slice are right. It needs no model files: every answer here is an error answer.
import HeliconDevice

/// `text` as a Swift string, given back to the library.
func take(_ text: UnsafeMutablePointer<CChar>?) -> String {
    defer { helicon_string_free(text) }
    return text.map { String(cString: $0) } ?? ""
}

var error: UnsafeMutablePointer<CChar>?
let answerer = helicon_answerer_new("/nowhere", "{}", &error)
let refused = take(error)
let state = take(helicon_check_file("/nowhere", #"{"name":"a","bytes":1,"sha256":"\#(String(repeating: "0", count: 64))"}"#))
guard answerer == nil, refused.contains(#""error""#), state == #"{"ok":"missing"}"# else {
    fatalError("unexpected: \(refused) \(state)")
}
print("ok")
