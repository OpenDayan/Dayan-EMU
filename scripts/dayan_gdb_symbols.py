"""Translate a Device loader record into a relocated GDB symbol file."""

import json
import re
import struct


ELF_HEADER = struct.Struct('<16sHHIQQQIHHHHHH')
SECTION = struct.Struct('<IIQQQQIIQQ')
SYMBOL = struct.Struct('<IBBHQQ')
RELOCATION = struct.Struct('<QQq')
KERNEL_RECORD = re.compile(r'k([0-9]+)\.debug')


class KernelSymbols:
    def __init__(self, directory):
        self.directory = directory
        self.modified = None
        self.seen = set()

    def new_records(self):
        modified = self.directory.stat().st_mtime_ns
        if modified == self.modified:
            return []
        self.modified = modified
        records = []
        for path in self.directory.iterdir():
            match = KERNEL_RECORD.fullmatch(path.name)
            if match and path not in self.seen:
                records.append((int(match[1]), path))
                self.seen.add(path)
        return [path for _, path in sorted(records)]

    @staticmethod
    def symbol_command(record):
        with record.open('rb') as source:
            addresses = {}
            for line in source:
                if line == b'\n':
                    break
                section, address = line.split()
                addresses[int(section)] = int(address, 16)
            image = bytearray(source.read())

        headers, table_offset, names = section_headers(image)
        prefix = (record.stem + '_').encode()
        renamed = {}
        for index, header in enumerate(headers):
            if header[1] == 2:  # SHT_SYMTAB
                renamed.update(rename_symbols(image, headers, index, prefix))
        rename_debug_strings(image, headers, names, renamed)

        # Give GDB each section address, including independent function sections.
        destination = record.with_suffix('.o')
        command = ['add-symbol-file', json.dumps(str(destination))]
        for index, address in addresses.items():
            if not 0 < index < len(headers) or not headers[index][2] & 2:
                raise ValueError('invalid loadable section index')
            header = headers[index]
            header[3] = address
            name = string_at(names, header[0]).decode()
            command.extend(('-s', json.dumps(name, ensure_ascii=False), hex(address)))
        for index, header in enumerate(headers):
            SECTION.pack_into(image, table_offset + index * SECTION.size, *header)
        destination.write_bytes(image)
        return ' '.join(command)


def section_headers(image):
    if len(image) < ELF_HEADER.size:
        raise ValueError('short ELF header')
    header = ELF_HEADER.unpack_from(image)
    if header[0][:6] != b'\x7fELF\x02\x01' or header[1:3] != (1, 243):
        raise ValueError('expected a little-endian RISC-V relocatable ELF')
    offset, entry_size, count, name_index = header[6], *header[11:14]
    if entry_size != SECTION.size or not 0 < name_index < count or offset + count * entry_size > len(image):
        raise ValueError('invalid section table')
    sections = [list(SECTION.unpack_from(image, offset + i * entry_size)) for i in range(count)]
    return sections, offset, section_bytes(image, sections[name_index])


def section_bytes(image, header):
    offset, length = header[4:6]
    if offset + length > len(image):
        raise ValueError('ELF section exceeds the file')
    return bytes(image[offset:offset + length])


def string_at(table, offset):
    end = table.find(b'\0', offset)
    if end < 0:
        raise ValueError('unterminated ELF string')
    return bytes(table[offset:end])


def rename_symbols(image, sections, index, prefix):
    table = sections[index]
    symbol_data = section_bytes(image, table)
    if table[9] != SYMBOL.size or len(symbol_data) % SYMBOL.size or not 0 < table[6] < len(sections):
        raise ValueError('invalid ELF symbol table')
    strings_header = sections[table[6]]
    strings = bytearray(section_bytes(image, strings_header))
    renamed = {}
    for position, symbol in enumerate(SYMBOL.iter_unpack(symbol_data)):
        name, kind, _, target, _, _ = symbol
        if not name or kind & 0xf not in (0, 1, 2) or not 0 < target < len(sections):
            continue
        if not sections[target][2] & 2:
            continue
        original = string_at(strings, name)
        if not original or original.startswith((b'.L', b'$')):
            continue
        struct.pack_into('<I', image, table[4] + position * SYMBOL.size, len(strings))
        renamed[original] = prefix + original
        strings.extend(renamed[original] + b'\0')
    strings_header[4] = len(image)
    strings_header[5] = len(strings)
    image.extend(strings)
    return renamed


def rename_debug_strings(image, sections, names, renamed):
    # Clang emits relocated references to .debug_str in both DWARF 4
    # (.debug_info) and DWARF 5 (.debug_str_offsets).
    section_names = [string_at(names, section[0]) for section in sections]
    if b'.debug_str' not in section_names or not renamed:
        return
    strings_index = section_names.index(b'.debug_str')
    strings_header = sections[strings_index]
    if strings_header[2] & 0x800:  # SHF_COMPRESSED
        return
    strings = bytearray(section_bytes(image, strings_header))
    offsets = {}
    for section in sections:
        if (section[1] != 4 or section[9] != RELOCATION.size or
                not 0 < section[6] < len(sections) or not 0 < section[7] < len(sections) or
                section_names[section[7]] not in (b'.debug_info', b'.debug_str_offsets')):
            continue
        raw_symbols = section_bytes(image, sections[section[6]])
        relocations = section_bytes(image, section)
        if len(relocations) % RELOCATION.size:
            raise ValueError('incomplete DWARF relocations')
        for index, (location, info, addend) in enumerate(RELOCATION.iter_unpack(relocations)):
            number, kind = info >> 32, info & 0xffffffff
            if kind not in (1, 2) or number >= len(raw_symbols) // SYMBOL.size:
                continue
            _, _, _, target, value, _ = SYMBOL.unpack_from(raw_symbols, number * SYMBOL.size)
            offset = value + addend
            if target != strings_index or not 0 <= offset < strings_header[5]:
                continue
            name = string_at(strings, offset)
            if name not in renamed:
                continue
            if name not in offsets:
                offsets[name] = len(strings)
                strings.extend(renamed[name] + b'\0')
            RELOCATION.pack_into(image, section[4] + index * RELOCATION.size,
                                 location, info, offsets[name] - value)
    if offsets:
        strings_header[4] = len(image)
        strings_header[5] = len(strings)
        image.extend(strings)
