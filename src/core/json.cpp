#include "json.hpp"

#include <cctype>
#include <cstdlib>

namespace json {

namespace {

struct Parser {
    const std::string& s;
    size_t i = 0;
    bool ok = true;

    explicit Parser(const std::string& text) : s(text) {}

    void ws() {
        while (i < s.size() && std::isspace((unsigned char)s[i])) ++i;
    }
    bool eat(char c) {
        ws();
        if (i < s.size() && s[i] == c) { ++i; return true; }
        return false;
    }
    std::string str() {
        std::string out;
        if (i >= s.size() || s[i] != '"') { ok = false; return out; }
        ++i;
        while (i < s.size() && s[i] != '"') {
            char c = s[i++];
            if (c != '\\') { out += c; continue; }
            if (i >= s.size()) break;
            char e = s[i++];
            switch (e) {
                case 'n': out += '\n'; break;
                case 't': out += '\t'; break;
                case 'r': out += '\r'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'u': {
                    if (i + 4 > s.size()) { ok = false; return out; }
                    unsigned cp = (unsigned)std::strtoul(s.substr(i, 4).c_str(), nullptr, 16);
                    i += 4;
                    // surrogate pair
                    if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                        unsigned lo = (unsigned)std::strtoul(s.substr(i + 2, 4).c_str(), nullptr, 16);
                        if (lo >= 0xDC00 && lo <= 0xDFFF) {
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            i += 6;
                        }
                    }
                    if (cp < 0x80) out += (char)cp;
                    else if (cp < 0x800) { out += (char)(0xC0 | (cp >> 6)); out += (char)(0x80 | (cp & 0x3F)); }
                    else if (cp < 0x10000) { out += (char)(0xE0 | (cp >> 12)); out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F)); }
                    else { out += (char)(0xF0 | (cp >> 18)); out += (char)(0x80 | ((cp >> 12) & 0x3F)); out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F)); }
                    break;
                }
                default: out += e;
            }
        }
        if (i >= s.size()) { ok = false; return out; }
        ++i;
        return out;
    }
    Value value() {
        ws();
        Value v;
        if (i >= s.size()) { ok = false; return v; }
        char c = s[i];
        if (c == '{') {
            ++i;
            v.type = Value::Object;
            ws();
            if (i < s.size() && s[i] == '}') { ++i; return v; }
            while (ok) {
                ws();
                std::string k = str();
                if (!ok || !eat(':')) { ok = false; break; }
                v.obj[k] = value();
                if (eat(',')) continue;
                if (eat('}')) break;
                ok = false;
            }
            return v;
        }
        if (c == '[') {
            ++i;
            v.type = Value::Array;
            ws();
            if (i < s.size() && s[i] == ']') { ++i; return v; }
            while (ok) {
                v.arr.push_back(value());
                if (eat(',')) continue;
                if (eat(']')) break;
                ok = false;
            }
            return v;
        }
        if (c == '"') { v.type = Value::String; v.str = str(); return v; }
        if (s.compare(i, 4, "true") == 0) { v.type = Value::Bool; v.b = true; i += 4; return v; }
        if (s.compare(i, 5, "false") == 0) { v.type = Value::Bool; v.b = false; i += 5; return v; }
        if (s.compare(i, 4, "null") == 0) { ++i; i += 3; return v; }
        if (c == '-' || std::isdigit((unsigned char)c)) {
            size_t j = i;
            if (s[j] == '-') ++j;
            while (j < s.size() && (std::isdigit((unsigned char)s[j]) || s[j] == '.' || s[j] == 'e' || s[j] == 'E' || s[j] == '+' || s[j] == '-')) ++j;
            v.type = Value::Number;
            v.num = std::strtod(s.substr(i, j - i).c_str(), nullptr);
            i = j;
            return v;
        }
        ok = false;
        return v;
    }
};

}  // namespace

Value Value::parse(const std::string& text, bool* ok) {
    Parser p(text);
    Value v = p.value();
    if (p.ok) {
        p.ws();
        if (p.i != text.size()) p.ok = false;
    }
    if (ok) *ok = p.ok;
    return v;
}

}  // namespace json
