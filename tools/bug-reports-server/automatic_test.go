package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"testing"
	"time"
)

const crashReport = `{"schema":1,"kind":"crash","day":"2026-12-23",
    "build":{"tag":"nightly-f290bbeded","commit":"f290bbeded0123456789f290bbeded0123456789","channel":"nightly","id":"0123456789abcdef0123456789abcdef"},
    "platform":{"os":"windows","os_version":"Windows 11 26200","arch":"x86_64"},
    "game":{"program_id":"0400C3F00006E000","version":"1.4.0"},"state":"running",
    "hardware":{"cpu":"AMD Ryzen 5 5600X","memory_gib":16,"gpu":"NVIDIA GeForce RTX 3060","gpu_driver":"581.47.0.0","gpu_api":"1.4.303"},
    "failure":{"code":"0xc0000005","where":"","thread":"GPU","frames":[{"module":"nvoglv64.dll","offset":"0x1b2c3d"},{"module":"lichii.exe","offset":"0x1c4e7a2"}]},
    "settings":{"resolution_setup":3,"use_vsync":false,"scale":1.25}}`

func (s *testServer) automatic(change func(map[string]any)) *sender {
	c := s.sender(nil)
	c.body = map[string]any{}
	if err := json.Unmarshal([]byte(crashReport), &c.body); err != nil {
		s.t.Fatal(err)
	}
	if change != nil {
		change(c.body)
	}
	return c
}

func (c *sender) report() answer {
	c.t.Helper()
	raw, err := json.Marshal(c.body)
	if err != nil {
		c.t.Fatal(err)
	}
	a := c.call("POST", "/v1/auto-reports", bytes.NewReader(raw), "Content-Type", "application/json")
	if a.status < 300 {
		c.id = a.json()["id"].(string)
	}
	return a
}

func part(body map[string]any, name string) map[string]any { return body[name].(map[string]any) }

func TestAutomaticReport(t *testing.T) {
	s := startServer(t, testConfig(t.TempDir()))
	c := s.automatic(nil)
	first := c.report().want(201, "").json()
	if first["state"] != "received" || first["delete_after"] != "2027-03-23T15:00:00Z" {
		t.Fatalf("got %v", first)
	}
	if again := c.report().want(200, "").json(); again["id"] != first["id"] {
		t.Fatalf("a repeated send made another report: %v", again)
	}
	part(c.body, "failure")["thread"] = "GPURender"
	c.report().want(409, "key_reused")

	detail := s.api("GET", "/reports/"+c.id, "").want(200, "").json()
	if detail["kind"] != "crash" || detail["matched_by"] != "automatic" || part(detail, "zip")["stored"] != false {
		t.Fatalf("got %v", detail)
	}
	summary := part(part(detail, "summary"), "automatic")
	if summary["cpu"] != "AMD Ryzen 5 5600X" || part(summary, "settings")["use_vsync"] != false {
		t.Fatalf("got %v", summary)
	}
	id := int(detail["problem_id"].(float64))
	problem := s.api("GET", fmt.Sprintf("/problems/%d", id), "").want(200, "").json()
	failure := part(problem, "failure")
	if problem["title"] != "Crash at nvoglv64.dll+0x1b2c3d" || failure["session"] != "automatic" || failure["build"] != "nightly-f290bbeded" ||
		failure["os"] != "windows" || len(failure["frames"].([]any)) != 2 {
		t.Fatalf("got %v", problem)
	}

	other := s.automatic(func(b map[string]any) { part(b, "hardware")["gpu"] = "AMD Radeon RX 7800 XT" })
	other.report().want(201, "")
	if got := s.api("GET", "/reports/"+other.id, "").json()["problem_id"]; got != detail["problem_id"] {
		t.Fatalf("the same crash went to problem %v", got)
	}

	c.call("DELETE", "/v1/reports/"+c.id, nil).want(204, "")
	c.call("GET", "/v1/reports/"+c.id, nil).want(404, "not_found")
	s.api("GET", "/reports/"+c.id, "").want(404, "not_found")
}

// A crash reported by hand and the same crash reported automatically are one problem.
func TestAutomaticJoinsLog(t *testing.T) {
	const program = "0400C3F00006E000"
	for name, test := range map[string]struct {
		line   string
		change func(map[string]any)
	}{
		"driver": {"Host crash: unhandled exception 0xc0000005 at nvoglv64.dll+0x1b2c3d on thread 7 \"GPU\", info 0x0 0x0; stack: nvoglv64.dll+0x1b2c3d lichii.exe+0x1c4e7a2", nil},
		"system module": {"Host crash: unhandled exception 0xe06d7363 at KERNELBASE.dll+0x1 on thread 7 \"GPU\", info 0x0 0x0; stack: KERNELBASE.dll+0x1 lichii.exe+0x2 lichii.exe+0x3",
			func(b map[string]any) {
				part(b, "failure")["code"] = "0xe06d7363"
				part(b, "failure")["frames"] = []frame{{"KERNELBASE.dll", "0x1"}, {"lichii.exe", "0x2"}, {"lichii.exe", "0x3"}}
			}},
		"abort": {"Host crash: abort() on thread 7 \"GPU\"; stack: lichii.exe+0x1 lichii.exe+0x2 ucrtbase.dll+0x3 lichii.exe+0x4",
			func(b map[string]any) {
				part(b, "failure")["code"] = "abort()"
				part(b, "failure")["frames"] = []frame{{"lichii.exe", "0x1"}, {"lichii.exe", "0x2"}, {"ucrtbase.dll", "0x3"}, {"lichii.exe", "0x4"}}
			}},
		"device lost": {"Device loss occurred! First seen at C:/src/video_core/renderer_vulkan/vk_scheduler.cpp:1392 (x) on thread 1", func(b map[string]any) {
			b["kind"] = "device_lost"
			b["failure"] = map[string]any{"code": "", "where": "vk_scheduler.cpp", "thread": "", "frames": []frame{}}
		}},
		"missing query results": {"Device loss occurred! First seen at C:/src/video_core/renderer_vulkan/vk_query_cache.cpp:166 (x) on thread 1", func(b map[string]any) {
			b["kind"] = "device_lost"
			b["failure"] = map[string]any{"code": "queries_missing", "where": "vk_query_cache.cpp", "thread": "", "frames": []frame{}}
		}},
		"out of memory": {"No memory for a 1024 byte staging buffer (usage 1)", func(b map[string]any) {
			b["kind"] = "out_of_memory"
			b["failure"] = map[string]any{"code": "", "where": "", "thread": "", "frames": []frame{}}
		}},
	} {
		t.Run(name, func(t *testing.T) {
			s := startServer(t, testConfig(t.TempDir()))
			c := s.automatic(test.change)
			c.report().want(201, "")
			problem := s.api("GET", "/reports/"+c.id, "").json()["problem_id"]
			log, err := readLog(bufio.NewReader(strings.NewReader("[   1.0] Frontend <Critical> a.cpp:1:F: " + test.line + "\n")))
			if err != nil {
				t.Fatal(err)
			}
			found := matchReport(program, "running", summary{Log: log})
			var want int64
			if found == nil || s.db.QueryRow("SELECT problem_id FROM rules WHERE fingerprint=?", found.fingerprint).Scan(&want) != nil || float64(want) != problem {
				t.Fatalf("the log gives %+v, which is not problem %v", found, problem)
			}
		})
	}
}

func TestAutomaticRefusesFreeText(t *testing.T) {
	s := startServer(t, testConfig(t.TempDir()))
	const name = "Jörmungandr Smith"
	for field, change := range map[string]func(map[string]any){
		"unknown field":   func(b map[string]any) { b["user"] = name },
		"unknown nested":  func(b map[string]any) { part(b, "hardware")["host"] = "pc" },
		"description":     func(b map[string]any) { b["description"] = "" },
		"kind":            func(b map[string]any) { b["kind"] = "manual" },
		"time of day":     func(b map[string]any) { b["day"] = "2026-12-23T15:04:05Z" },
		"local build":     func(b map[string]any) { part(b, "build")["tag"] = "dev-f290bbeded" },
		"dev channel":     func(b map[string]any) { part(b, "build")["channel"] = "dev" },
		"wrong channel":   func(b map[string]any) { part(b, "build")["channel"] = "stable" },
		"system":          func(b map[string]any) { part(b, "platform")["os_version"] = name },
		"homebrew":        func(b map[string]any) { part(b, "game")["program_id"] = "0512345678ABCDEF" },
		"game version":    func(b map[string]any) { part(b, "game")["version"] = "1.0 by Smith" },
		"game title":      func(b map[string]any) { part(b, "game")["title"] = "x" },
		"processor":       func(b map[string]any) { part(b, "hardware")["cpu"] = name },
		"driver":          func(b map[string]any) { part(b, "hardware")["gpu_driver"] = "Smith 1" },
		"path as source":  func(b map[string]any) { part(b, "failure")["where"] = "C:/Users/smith/a.cpp" },
		"path as module":  func(b map[string]any) { part(b, "failure")["frames"] = []frame{{"C:\\Users\\smith\\a.dll", "0x1"}} },
		"thread":          func(b map[string]any) { part(b, "failure")["thread"] = name },
		"code":            func(b map[string]any) { part(b, "failure")["code"] = "Smith" },
		"no frames":       func(b map[string]any) { part(b, "failure")["frames"] = []frame{} },
		"too many frames": func(b map[string]any) { part(b, "failure")["frames"] = make([]frame, 65) },
		"text setting":    func(b map[string]any) { part(b, "settings")["device_name"] = name },
		"setting name":    func(b map[string]any) { part(b, "settings")["Smith"] = 1 },
		"huge setting":    func(b map[string]any) { part(b, "settings")["a"] = json.Number("1e10000") },
		"setting list":    func(b map[string]any) { part(b, "settings")["a"] = []int{1} },
		"too large":       func(b map[string]any) { part(b, "hardware")["cpu"] = strings.Repeat("a", maxAutomaticBytes) },
	} {
		t.Run(field, func(t *testing.T) {
			s.t = t
			s.automatic(change).report().want(400, "invalid_request")
		})
	}
	var rows int
	if err := s.db.QueryRow("SELECT count(*) FROM reports").Scan(&rows); err != nil || rows != 0 {
		t.Fatalf("%d refused reports were stored, %v", rows, err)
	}
}

func TestAutomaticNumbers(t *testing.T) {
	s := startServer(t, testConfig(t.TempDir()))
	outOfMemory := func(b map[string]any) {
		b["kind"] = "out_of_memory"
		b["memory"] = map[string]any{"pc_limit_mib": 46080, "pc_left_mib": 0, "pc_lichii_mib": 26973, "graphics_used_mib": 7801,
			"graphics_available_mib": 8064, "refused_graphics_kib": 65536}
	}
	noGraphics := func(b map[string]any) {
		b["kind"], b["state"] = "launch_failed", "loading"
		b["failure"] = map[string]any{"code": "video_core", "where": "", "thread": "", "frames": []frame{}}
		b["graphics_start"] = map[string]any{"error": "VK_ERROR_INITIALIZATION_FAILED", "cards": 0}
	}
	for name, test := range map[string]struct {
		change func(map[string]any)
		want   string
	}{
		"out of memory": {outOfMemory, `{"memory":{"graphics_available_mib":8064,"graphics_used_mib":7801,"pc_left_mib":0,"pc_lichii_mib":26973,"pc_limit_mib":46080,"refused_graphics_kib":65536}}`},
		"no graphics":   {noGraphics, `{"graphics_start":{"cards":0,"error":"VK_ERROR_INITIALIZATION_FAILED"}}`},
	} {
		t.Run(name, func(t *testing.T) {
			s.t = t
			numbers := func(from map[string]any) string {
				kept := map[string]any{}
				for _, key := range []string{"memory", "graphics_start"} {
					if value, found := from[key]; found {
						kept[key] = value
					}
				}
				raw, _ := json.Marshal(kept)
				return string(raw)
			}
			c := s.automatic(test.change)
			c.report().want(201, "")
			detail := s.api("GET", "/reports/"+c.id, "").want(200, "").json()
			if got := numbers(part(part(detail, "summary"), "automatic")); got != test.want {
				t.Fatalf("the report has %s, want %s", got, test.want)
			}
			// A newer report from an older build joins the same problem, and doesn't hide the numbers.
			s.advance(time.Minute)
			older := s.automatic(func(b map[string]any) {
				test.change(b)
				delete(b, "memory")
				delete(b, "graphics_start")
			})
			older.report().want(201, "")
			problem := s.api("GET", fmt.Sprintf("/problems/%v", detail["problem_id"]), "").want(200, "").json()
			if part(problem, "failure")["report_id"] != older.id {
				t.Fatalf("the older build's report is not in the problem: %v", problem["failure"])
			}
			if got := part(problem, "numbers"); got["report_id"] != c.id || numbers(got) != test.want {
				t.Fatalf("the problem has %v, want %s from %s", got, test.want, c.id)
			}
		})
	}
	c := s.automatic(nil)
	c.report().want(201, "")
	detail := s.api("GET", "/reports/"+c.id, "").json()
	if problem := s.api("GET", fmt.Sprintf("/problems/%v", detail["problem_id"]), "").json(); problem["numbers"] != nil {
		t.Fatalf("a problem without numbers has %v", problem["numbers"])
	}
}

func TestAutomaticRefusesWrongNumbers(t *testing.T) {
	s := startServer(t, testConfig(t.TempDir()))
	memory := func(key string, value any) func(map[string]any) {
		return func(b map[string]any) { b["memory"] = map[string]any{key: value} }
	}
	start := func(key string, value any) func(map[string]any) {
		return func(b map[string]any) {
			b["kind"], b["failure"] = "launch_failed", map[string]any{"code": "video_core", "where": "", "thread": "", "frames": []frame{}}
			b["graphics_start"] = map[string]any{key: value}
		}
	}
	for name, change := range map[string]func(map[string]any){
		"unknown number":    memory("page_file_mib", 1),
		"text":              memory("pc_left_mib", "1"),
		"fraction":          memory("pc_left_mib", 1.5),
		"negative":          memory("pc_left_mib", -1),
		"too much":          memory("pc_lichii_mib", maxMemoryMiB+1),
		"huge request":      memory("refused_pc_kib", json.Number("9223372036854775807")),
		"exact limit":       memory("pc_limit_mib", 46185),
		"exact budget":      memory("graphics_available_mib", 8100),
		"list":              func(b map[string]any) { b["memory"] = []int{1} },
		"path as error":     start("error", "C:/Users/smith"),
		"text as error":     start("error", "VK_ERROR_ by Smith"),
		"no error":          start("error", "VK_SUCCESS"),
		"long error":        start("error", "VK_ERROR_"+strings.Repeat("A", 80)),
		"too many cards":    start("cards", maxCards+1),
		"card name":         start("cards", "NVIDIA GeForce RTX 3060"),
		"unknown start key": start("card", 1),
		"crash with a start error": func(b map[string]any) {
			b["graphics_start"] = map[string]any{"cards": 1}
		},
	} {
		t.Run(name, func(t *testing.T) {
			s.t = t
			s.automatic(change).report().want(400, "invalid_request")
		})
	}
}

func TestAutomaticTitles(t *testing.T) {
	s := startServer(t, testConfig(t.TempDir()))
	linux := func(frames ...frame) func(map[string]any) {
		return func(b map[string]any) {
			part(b, "platform")["os"], part(b, "platform")["os_version"] = "linux", "Ubuntu 24.04"
			part(b, "failure")["code"], part(b, "failure")["frames"] = "SIGABRT", frames
		}
	}
	launch := func(code string) func(map[string]any) {
		return func(b map[string]any) {
			b["kind"], b["state"] = "launch_failed", "loading"
			b["failure"] = map[string]any{"code": code, "where": "", "thread": "", "frames": []frame{}}
		}
	}
	seen := map[float64]string{}
	for _, test := range []struct {
		title, happened string
		change          func(map[string]any)
	}{
		{"Crash: SIGABRT", "crashed", linux(frame{"libc.so.6", "0x1"}, frame{"lichii", "0x2"})},
		{"Crash: SIGABRT", "crashed", linux(frame{"libc.so.6", "0x1"}, frame{"lichii", "0x3"})},
		{"Crash: SIGABRT", "crashed", linux(frame{"libc.so.6", "0x1"})},
		{"Crash in the game's code", "crashed", func(b map[string]any) { part(b, "failure")["frames"] = []frame{{"guest", "0x0"}} }},
		{"The graphics driver could not start", "failed_to_start", launch("video_core")},
		{"Not enough memory to start the game", "failed_to_start", launch("memory")},
		{"The game did not start", "failed_to_start", launch("unknown")},
	} {
		c := s.automatic(test.change)
		c.report().want(201, "")
		id := s.api("GET", "/reports/"+c.id, "").json()["problem_id"].(float64)
		problem := s.api("GET", fmt.Sprintf("/problems/%d", int(id)), "").json()
		if problem["title"] != test.title || problem["happened"] != test.happened {
			t.Errorf("got %v, %v; want %s, %s", problem["title"], problem["happened"], test.title, test.happened)
		}
		if before, found := seen[id]; found {
			t.Errorf("%s joined %s", test.title, before)
		}
		seen[id] = test.title
	}
}

func TestAutomaticLimits(t *testing.T) {
	config := testConfig(t.TempDir())
	config.automaticDaily = automaticPerHour + 1
	s := startServer(t, config)
	first := s.automatic(nil)
	for range automaticPerHour {
		c := s.automatic(nil)
		c.address = first.address
		c.report().want(201, "")
	}
	first.report().want(429, "rate_limited")
	manual := s.sender(bundle())
	manual.address = first.address
	manual.create().want(201, "")

	s.automatic(nil).report().want(201, "")
	s.automatic(nil).report().want(503, "not_accepting")
	s.sender(bundle()).create().want(201, "")
	s.advance(24 * time.Hour)
	first.report().want(201, "")
	s.server.automaticDaily = 0
	s.automatic(nil).report().want(503, "not_accepting")
}

func TestAutomaticExpires(t *testing.T) {
	s := startServer(t, testConfig(t.TempDir()))
	c := s.automatic(nil)
	c.report().want(201, "")
	s.advance(90*24*time.Hour + time.Second)
	if err := s.sweep(context.Background()); err != nil {
		t.Fatal(err)
	}
	c.call("GET", "/v1/reports/"+c.id, nil).want(404, "not_found")
	var problems int
	if err := s.db.QueryRow("SELECT count(*) FROM problems").Scan(&problems); err != nil || problems != 0 {
		t.Fatalf("%d problems are left, %v", problems, err)
	}
}
