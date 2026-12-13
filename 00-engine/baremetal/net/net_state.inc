; --- Bare-Metal Network Stack (NIC HAL + ARP/IPv4/ICMP/DHCP/TCP/HTTP) ---
%include "hal/net_layout.inc"
reserve_align 64
net_ops:            resq 1
net_ecam:           resq 1
net_pci_record:     resq 1
net_mmio:           resq 1
net_name_ptr:       resq 1
net_pci_id:         resd 1
net_rx_cur:         resd 1
net_tx_cur:         resd 1
net_rx_cur_len:     resd 1
net_up:             resb 1
net_dhcp_ok:        resb 1
net_in_infer:       resb 1
dhcp_state:         resb 1
dhcp_bcast:         resb 1
reserve_align 8
net_mac:            resb 8
net_ip:             resd 1
net_mask:           resd 1
net_gw:             resd 1
net_pm_last:        resd 1
net_ip_id:          resw 1
resw 1
dhcp_xid:           resd 1
dhcp_offered_ip:    resd 1
dhcp_server_ip:     resd 1
dhcp_offered_mask:  resd 1
dhcp_offered_gw:    resd 1
resd 1
net_pm_ticks:       resq 1
net_tsc_base:       resq 1
net_tsc_per_ms:     resq 1
hud_idle_skip:      resd 1
resd 1
net_rx_pkts:        resq 1
net_tx_pkts:        resq 1
http_req_count:     resq 1
http_gen_fn:        resq 1
http_model_name:    resq 1
http_req_max_tokens: resq 1
http_req_msg_count: resq 1
http_msg_text_cur:  resq 1
http_req_stream:    resb 1
resb 3
http_utf8_len:      resd 1
http_gen_len:       resd 1
resd 1
http_gen_req:       resq 8
http_gen_stats:     resq 4
net_fmt_buf:        resb 64
http_json_key:      resb 64
http_json_val:      resb 64
net_arp_table:      resb 16 * 16
net_tcp_conns:      resb 32 * 64
net_arp_tx_buf:     resb 64
net_dhcp_buf:       resb 512
http_utf8_carry:    resb 512
http_hdr_buf:       resb 1024
http_sse_buf:       resb 2048
net_rx_frame_buf:   resb 2048
net_tx_frame_buf:   resb 2048
net_ip_tx_buf:      resb 2048
net_udp_tx_buf:     resb 2048
net_icmp_buf:       resb 2048
net_tcp_seg_buf:    resb 2048
http_msgs:          resb 64 * 24
http_msg_text_buf:  resb 16384
http_gen_buf:       resb 32768
http_resp_buf:      resb 65536
http_token:         resb 33             ; 32 hex digits + NUL, empty on entropy failure
reserve_align 4096
net_rx_ring:        resb NET_RX_DESC_CNT * 16
reserve_align 4096
net_tx_ring:        resb NET_TX_DESC_CNT * 16
reserve_align 4096
net_rx_bufs:        resb NET_RX_DESC_CNT * NET_PKT_BUF_STRIDE
reserve_align 4096
net_tx_bufs:        resb NET_TX_DESC_CNT * NET_PKT_BUF_STRIDE
reserve_align 4096
net_tcp_rx_bufs:    resb TCP_MAX_CONNS * TCP_RX_BUF_CAP
reserve_align 4096
net_tcp_tx_bufs:    resb 32 * 16384
