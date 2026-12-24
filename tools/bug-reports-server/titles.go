package main

import (
	"database/sql/driver"
	_ "embed"
	"strconv"
	"strings"
	"sync"

	"modernc.org/sqlite"
)

// titleList has a line "ID<tab>name" for each known application. update_titles.py makes it.
//
//go:embed titles.tsv
var titleList string

var titles = sync.OnceValue(func() map[uint64]string {
	names := make(map[uint64]string, strings.Count(titleList, "\n"))
	for line := range strings.Lines(titleList) {
		id, name, found := strings.Cut(strings.TrimSuffix(line, "\n"), "\t")
		if number, err := strconv.ParseUint(id, 16, 64); found && err == nil {
			names[number] = name
		}
	}
	return names
})

const (
	// An application's low 13 bits are zero. Its DLC has addOnBit, its updates have updateBit, and the rest is an index.
	applicationMask = ^uint64(0x1fff)
	addOnBit        = 0x1000
	updateBit       = 0x800
	platformMask    = uint64(0xff) << 56
	switch1         = uint64(0x01) << 56
	switch2         = uint64(0x04) << 56
)

// listedTitle is the name of the game a program ID belongs to, or empty when the list doesn't have it. An update or DLC
// gets the name of its game. A Switch 2 Edition has the ID of the Switch 1 game with 04 in front, and the index of its
// upgrade pack at the end.
func listedTitle(program string) string {
	id, err := strconv.ParseUint(program, 16, 64)
	if err != nil || len(program) != 16 {
		return ""
	}
	names := titles()
	onSwitch1 := id&^platformMask | switch1
	application := id & applicationMask
	if application&^platformMask == 0 {
		// The console's own programs are numbered one by one.
		if name := names[id]; name != "" || id&platformMask != switch2 {
			return name
		}
		return names[onSwitch1]
	}
	if name := names[application]; name != "" || id&platformMask != switch2 {
		return name
	}
	name := names[onSwitch1&applicationMask]
	if index := id &^ applicationMask &^ updateBit; name != "" && index != 0 && index&addOnBit == 0 {
		name += " – Nintendo Switch 2 Edition"
	}
	return name
}

func init() {
	sqlite.MustRegisterDeterministicScalarFunction("listed_title", 1, func(_ *sqlite.FunctionContext, args []driver.Value) (driver.Value, error) {
		program, _ := args[0].(string)
		return listedTitle(program), nil
	})
}
