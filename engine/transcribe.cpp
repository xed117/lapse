// LAPSE - Language-Agnostic subtitle synchronization engine
// Copyright (C) 2026 Rasmus Stisen Jensen (rs-jensen)
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program. If not, see <https://www.gnu.org/licenses/>.

#include "transcribe.h"
#include "decoder.h"
#include "log.h"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>
#include <algorithm>
#include <cctype>
#include <iostream>

static std::string in_quotes(const std::string& s) {
#ifdef _WIN32
    return "\"" + s + "\"";
#else
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    return out + "'";
#endif
}

// True when the model file is English-only, judged by its name ending in ".en" before the extension, ggml-base.en.bin.
static bool english_only(const std::string& model) {
    std::string stem = std::filesystem::path(model).stem().string();
    return stem.size() > 3 && stem.compare(stem.size() - 3, 3, ".en") == 0;
}

// The whole "-dtw <value>" piece of the command line, or the empty string when DTW is unset.
// whisper-cli takes a preset name here (tiny, base.en, large.v3.turbo...), we hand it over as given.
// Upstream sniffs the preset out of the model file name instead; the fork keeps the caller's
// explicit --dtw choice, so that name sniffer would sit unused and is left out.
static std::string dtw_argument(const std::optional<std::string>& dtw) {
    if (!dtw || dtw->empty()) return "";
    return " -dtw " + in_quotes(*dtw);
}

// Upstream's review fix: the Unicode ranges holding punctuation and symbols, so the
// letter test below can tell real word text apart from them in any script, not just ASCII.
static const unsigned not_letters[][2] = {
    {0x80, 0xBF}, {0xD7, 0xD7}, {0xF7, 0xF7}, {0x60C, 0x60C}, {0x61B, 0x61F}, {0x964, 0x965},
    {0x2000, 0x2BFF}, {0x3000, 0x303F}, {0xFE10, 0xFE6F}, {0xFF00, 0xFF0F}, {0xFF1A, 0xFF20},
    {0xFF3B, 0xFF40}, {0xFF5B, 0xFF65}, {0x1F000, 0x1FAFF},
};

// Upstream's review fix: a token is a word when it holds a letter of any script, replacing
// the fork's coarse "isalnum or any high byte" test that also accepted stray non-Latin punctuation.
static bool has_letter(const std::string& text) {
    for (size_t i = 0; i < text.size(); i++) {
        unsigned char c = text[i];
        if (c < 0x80) {
            if (isalnum(c)) return true;
            continue;
        }

        int extra = c >= 0xF8 ? 0 : c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC0 ? 1 : 0;
        if (!extra || i + extra >= text.size()) continue;
        unsigned code = c & (0x3F >> extra);
        bool whole = true;
        for (int k = 1; k <= extra; k++) {
            unsigned char next = text[i + k];
            if ((next & 0xC0) != 0x80) whole = false;
            code = code << 6 | (next & 0x3F);
        }
        if (!whole) continue;
        i += extra;

        bool symbol = false;
        for (auto& range : not_letters)
            if (code >= range[0] && code <= range[1]) symbol = true;
        if (!symbol) return true;
    }
    return false;
}

// Upstream's review fix: the quote that ends a JSON string, skipping the ones escaped
// with backslashes, which used to cut words containing a quotation mark in half.
static size_t closing_quote(const std::string& json, size_t from) {
    size_t end = from;
    while ((end = json.find('"', end)) != std::string::npos) {
        size_t slashes = 0;
        while (end - slashes > from && json[end - slashes - 1] == '\\') slashes++;
        if (slashes % 2 == 0) break;
        end++;
    }
    return end;
}

// Read the whole number written after key inside json[from, upto), -1 when the key is missing or out of range.
static long json_number(const std::string& json, const std::string& key, size_t from, size_t upto) {
    size_t at = json.find(key, from);
    if (at == std::string::npos || at >= upto) return -1;
    return strtol(json.c_str() + at + key.size(), nullptr, 10);
}

std::vector<int> spoken_words(const std::string& wav, const std::string& model, std::optional<std::string> lang, std::optional<std::string> dtw) {
    const char* cli = std::getenv("LAPSE_WHISPER_CLI");
    int threads = worker_threads();
    std::string out = (std::filesystem::temp_directory_path() /
        ("lapse-words-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))).string();

    // A language the caller named wins; otherwise keep the old guess of "en" for a .en model and "auto" for the rest.
    std::string language = (lang && !lang->empty()) ? *lang : (english_only(model) ? "en" : "auto");

    // -dtw joins the command only when the caller set it, in its usual place, quoted like every other path.
    const bool dtw_on = dtw && !dtw->empty();
    std::string command = in_quotes(cli ? cli : "whisper-cli") + " -m " + in_quotes(model) + " -f " + in_quotes(wav) +
        " -ojf -of " + in_quotes(out) + dtw_argument(dtw) + " -nfa -np -t " + std::to_string(threads) +
        " -l " + in_quotes(language);
#ifdef _WIN32
    command = "\"" + command + " > NUL 2>&1\"";
#else
    command += " > /dev/null 2>&1";
#endif

    say() << "Listening for words with " << model << ", this takes a while\n";
    int status = std::system(command.c_str());

    std::ifstream in(out + ".json");
    std::stringstream all;
    all << in.rdbuf();
    std::string json = all.str();
    in.close();
    std::error_code ec;
    std::filesystem::remove(out + ".json", ec);

    if (status != 0 || json.empty()) {
        std::cerr << "whisper-cli did not run, put it on the PATH or point LAPSE_WHISPER_CLI at it\n";
        return {};
    }

    // Each token of the transcription carries its own moment: t_dtw in centiseconds, only meaningful when DTW
    // ran, and offsets.from in milliseconds, which -ojf writes out either way. We read the one that matches how
    // we ran whisper-cli, and never let a lookup cross into the token that follows.
    // Upstream's review fix also holds back the words of bracketed labels, [APPLAUSE] and the like,
    // so they are not timed as speech while the label is still open.
    std::vector<int> words, held;
    bool label = false;
    size_t at = 0;
    size_t prev_end = 0;
    while ((at = json.find("\"text\": \"", at)) != std::string::npos) {
        size_t text_at = at;
        at += 9;
        size_t end = closing_quote(json, at);
        if (end == std::string::npos) break;
        std::string text = json.substr(at, end - at);
        size_t next = json.find("\"text\": \"", end);

        // The moment this token belongs to, read the way we ran whisper-cli: t_dtw in centiseconds when
        // DTW ran, looked up only inside this token's own entry, and offsets.from when it did not, which
        // -ojf writes ahead of the text, so it is searched backwards from the text and never allowed to
        // reuse the block of the token before it.
        long when = -1;
        if (dtw_on) {
            size_t stop = (next == std::string::npos) ? json.size() : next;
            long centis = json_number(json, "\"t_dtw\": ", end, stop);
            if (centis >= 0) when = centis * 10;
        } else {
            size_t offsets = json.rfind("\"offsets\"", text_at);
            if (offsets != std::string::npos && offsets < prev_end) offsets = std::string::npos;
            if (offsets != std::string::npos) when = json_number(json, "\"from\": ", offsets, text_at);
        }
        prev_end = end;

        // Upstream's review fix: a token carrying no moment of its own ends the run it belongs to, so
        // the words held back for an unclosed label join the list and the label state starts over.
        if (when < 0) {
            words.insert(words.end(), held.begin(), held.end());
            held.clear();
            label = false;
            continue;
        }
        if (text.rfind("[_", 0) == 0 || text.rfind("<|", 0) == 0) continue;

        // Upstream's review fix: only text holding a letter of any script is a word, which keeps CJK,
        // Cyrillic and Arabic words that the C-locale isalnum would have dropped while still rejecting
        // punctuation-only tokens, and words inside a bracketed label are held back rather than timed.
        if (text.find_first_of("[(") != std::string::npos) label = true;
        if (has_letter(text)) (label ? held : words).push_back((int)when);
        if (label && text.find_first_of("])") != std::string::npos) {
            label = false;
            held.clear();
        }
    }
    words.insert(words.end(), held.begin(), held.end());
    std::sort(words.begin(), words.end());
    return words;
}
