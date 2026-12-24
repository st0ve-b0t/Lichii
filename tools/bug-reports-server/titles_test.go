package main

import (
	"fmt"
	"regexp"
	"strings"
	"testing"
	"unicode/utf8"
)

func TestTitleList(t *testing.T) {
	line := regexp.MustCompile("^0[14][0-9A-F]{14}\t[^\t]+$")
	previous, count := "", 0
	for text := range strings.Lines(titleList) {
		text = strings.TrimSuffix(text, "\n")
		if text == "" || text[0] == '#' {
			continue
		}
		id, name, _ := strings.Cut(text, "\t")
		if !line.MatchString(text) || id <= previous || !utf8.ValidString(name) || name != cleanLine(name, 1000) {
			t.Errorf("bad or unsorted line %q", text)
		}
		previous = id
		count++
	}
	if count < 25000 || len(titles()) != count {
		t.Fatalf("%d lines and %d names", count, len(titles()))
	}
	for _, needed := range []string{"Copyright (c) 2019 Blake Warner", "Copyright (c) 2026 seedds", "Permission is hereby granted"} {
		if !strings.Contains(titleList, needed) {
			t.Errorf("the list lost its licence: %q", needed)
		}
	}
}

func TestListedTitle(t *testing.T) {
	for id, want := range map[string]string{
		"0100000000001000": "HOME Menu",
		"0100000000001005": "Error screen",
		"0100000000001008": "Keyboard",
		"0100000000001009": "Mii editor",
		"0400000000001009": "Mii editor",
		"0400000000001041": "Keyboard",
		"0100000000001FFF": "",
		"0100000000010000": "Super Mario Odyssey",
		"01000CA004DCA000": "Human: Fall Flat",
		"01003BC0000A0000": "Splatoon 2",
		"01003C700009C000": "Splatoon 2",
		"01006A800016E000": "Super Smash Bros. Ultimate",
		"010074F013262000": "Xenoblade Chronicles 3",
		"01007EF00011E000": "The Legend of Zelda: Breath of the Wild",
		"010099C022B96000": "Super Mario Galaxy",
		"0100BDE00862A000": "Mario Tennis Aces",
		"0100C3601518C000": "Sid Meier's Civilization VII",
		"0100DCA0064A6000": "Luigi's Mansion 3",
		"0100E95004038000": "Xenoblade Chronicles 2",
		"0100ECD018EBE000": "Paper Mario: The Thousand-Year Door",
		"0100FD8022DAA000": "Super Mario Galaxy 2",
		"0100FF500E34A000": "Xenoblade Chronicles Definitive Edition",
		"0400101024F7A000": "Resident Evil 7 Biohazard Gold Edition",
		"0400380020056000": "Splatoon Raiders",
		"040041E0212AE000": "Fast Fusion",
		"0400486024DEC000": "The Legend of Zelda: Ocarina of Time",
		"040074A01BF12000": "Donkey Kong Bananza",
		"040077201BE50000": "Kirby Air Riders",
		"04007C6028AA8000": "Yoshi and the Mysterious Book Demo",
		"04007EF01F8AE000": "Fire Emblem: Fortune's Weave",
		"04008E001F098000": "Nintendo Switch Sports Resort",
		"04009570209F8000": "Hogwarts Legacy",
		"0400A3A01EE4C000": "Pokémon Pokopia",
		"0400C3F00006E000": "Mario Kart World",
		"0400FED0215A4000": "Star Wars Outlaws",
		// Switch 2 Editions.
		"04004D300C5AE001": "Kirby and the Forgotten Land – Nintendo Switch 2 Edition + Star-Crossed World",
		"0400965017338001": "Super Mario Party Jamboree – Nintendo Switch 2 Edition + Jamboree TV",
		"0400F2C0115B6001": "The Legend of Zelda: Tears of the Kingdom – Nintendo Switch 2 Edition",
		// An edition the list doesn't have, and a free Switch 2 update, which is still the same game.
		"0400DCA0064A6001": "Luigi's Mansion 3 – Nintendo Switch 2 Edition",
		"0400DCA0064A6801": "Luigi's Mansion 3 – Nintendo Switch 2 Edition",
		"0400DCA0064A6000": "Luigi's Mansion 3",
		// Updates and DLC.
		"0100DCA0064A6800": "Luigi's Mansion 3",
		"0100DCA0064A7001": "Luigi's Mansion 3",
		"0400C3F00006E800": "Mario Kart World",
		"0400F2C0115B6801": "The Legend of Zelda: Tears of the Kingdom – Nintendo Switch 2 Edition",
		"040074A01BF13001": "Donkey Kong Bananza",
		"0100BAD0BAD0B000": "",
		"0512345678ABCDEF": "",
		"100DCA0064A6000":  "",
		"":                 "",
	} {
		if got := listedTitle(id); got != want {
			t.Errorf("%s: %q, want %q", id, got, want)
		}
	}
}

func TestListedTitleWinsEverywhere(t *testing.T) {
	const unlisted, name = "0400BAD0BAD0C000", "Luigi's Mansion 3"
	s := startServer(t, testConfig(t.TempDir()))
	problem := func(program, title string) (path, id string) {
		id = s.submit(bundle(entry{currentLog, boot(program) + critical(deviceLost)}), all(set("game.program_id", program), set("game.title", title)))
		s.readAll()
		return fmt.Sprintf("/problems/%v", s.get("/reports/"+id, "problem_id")), id
	}
	automatic := s.automatic(set("game.program_id", "0100DCA0064A6000"))
	automatic.report().want(201, "")
	file, fileID := problem("0100DCA0064A6000", "lm3-final[v0].nsp")
	update, _ := problem("0100DCA0064A6800", "ルイージマンション３")
	other, otherID := problem(unlisted, "My Homebrew")
	nameless, namelessID := problem("0400BAD0BAD0E000", "")

	for path, want := range map[string]string{file: name, update: name, other: "My Homebrew", nameless: ""} {
		if got := s.get(path, "game", "title"); got != want {
			t.Errorf("%s: %q, want %q", path, got, want)
		}
	}
	for id, want := range map[string]string{automatic.id: name, fileID: name, otherID: "My Homebrew", namelessID: ""} {
		if got := s.get("/reports/"+id, "game", "title"); got != want {
			t.Errorf("%s: %q, want %q", id, got, want)
		}
	}
	for _, item := range s.get("/games", "games").([]any) {
		id := dig(t, item, "program_id").(string)
		if want := map[string]string{unlisted: "My Homebrew"}[id]; dig(t, item, "title") != want && dig(t, item, "title") != name {
			t.Errorf("filter: %v", item)
		}
	}
	for query, want := range map[string][2]int{"luigi%27s+mansion": {3, 3}, "lm3-final": {0, 0}, "homebrew": {1, 1}, "0400BAD0BAD0E000": {1, 1}} {
		reports, problems := len(s.ids("/reports?q="+query)), int(s.get("/problems?q="+query, "total").(float64))
		if reports != want[0] || problems != want[1] {
			t.Errorf("%s: %d reports and %d problems, want %v", query, reports, problems, want)
		}
	}
	if brief := s.get(file+"/brief", "text").(string); !strings.Contains(brief, name) || strings.Contains(brief, "lm3-final") {
		t.Errorf("brief: %s", brief)
	}
}
