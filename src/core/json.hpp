// json.hpp — tiny JSON reader/writer (GitHub API payloads, config, release info).
#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace json {

struct Value {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<Value> arr;
    std::map<std::string, Value> obj;

    Value() = default;
    static Value parse(const std::string& text, bool* ok = nullptr);

    bool is_null() const { return type == Null; }
    bool is_string() const { return type == String; }
    bool is_array() const { return type == Array; }
    bool is_object() const { return type == Object; }

    const Value* get(const std::string& key) const {
        if (type != Object) return nullptr;
        auto it = obj.find(key);
        return it == obj.end() ? nullptr : &it->second;
    }
    std::string get_string(const std::string& key, const std::string& def = "") const {
        const Value* v = get(key);
        return v && v->type == String ? v->str : def;
    }
    long long get_int(const std::string& key, long long def = 0) const {
        const Value* v = get(key);
        return v && v->type == Number ? (long long)v->num : def;
    }
    bool get_bool(const std::string& key, bool def = false) const {
        const Value* v = get(key);
        return v && v->type == Bool ? v->b : def;
    }
    const std::vector<Value>& array() const { return arr; }
};

}  // namespace json
